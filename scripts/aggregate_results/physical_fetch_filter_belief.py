"""Two-byte projection of an empirical response posterior for FetchSlide."""
from __future__ import annotations

import argparse
import json
from numbers import Integral
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_filter as F


C = F.C
SIZE = 16384


def root_mass(error):
    z = np.exp(-.65*(error.astype(np.float64)-error.min(1, keepdims=True)))
    return z/np.sqrt((z*z).sum(1, keepdims=True))


class Belief:
    """The shared projection dictionary is independent of development histories."""

    def __init__(self, bins, y, seed, size=SIZE):
        if not isinstance(size, Integral) or not 257 <= int(size) <= 65536:
            raise ValueError("Need a prior, 256 observations and at most 65536 states")
        self.size = int(size)
        self.y = y
        tok = np.arange(256, dtype=np.int16)
        self.error = (bins[:, tok//16].T.astype(np.int16)-tok[:, None]%16)**2
        self.code = np.zeros((self.size, len(bins)), dtype=np.int16)
        self.code[1:257] = self.error
        self.roots = np.empty(self.code.shape, dtype=np.float32)
        rng = np.random.default_rng(int(seed))
        n = self.size-257
        ids = rng.integers(0, len(bins), n)
        lengths = rng.integers(2, 9, n)
        speeds = rng.random((n, 16)).argsort(1)[:, :8]
        response = bins[ids[:, None], speeds]
        token = speeds*16+response
        for i in range(0, n, 256):
            part = slice(i, min(i+256, n))
            dst = self.code[257:][part]
            for j in range(8):
                dst += self.error[token[part, j]]*(j < lengths[part, None])
        for i in range(0, self.size, 256):
            block = self.code[i:i+256]
            block -= block.min(1, keepdims=True)
            self.roots[i:i+256] = root_mass(block)
        self.shared_bytes = sum(x.nbytes for x in (self.y, self.code, self.roots, self.error))

    def initial(self, n):
        return np.zeros(n, dtype=np.uint16)

    def step(self, state, token):
        F.check_state(state, self.size, token)
        packed = state.astype(np.int32)*256+token
        key, inverse = np.unique(packed, return_inverse=True)
        result = np.empty(len(key), dtype=np.uint16)
        for pos in range(0, len(key), 256):
            k = key[pos:pos+256]
            updated = self.code[k//256]+self.error[k%256]
            mass = root_mass(updated).astype(np.float32)
            affinity = mass @ self.roots.T
            if not np.isfinite(affinity).all():
                raise ValueError("Nonfinite projection")
            result[pos:pos+len(k)] = affinity.argmax(1)
        return result[inverse.reshape(-1)]

    def decode(self, state):
        F.check_state(state, self.size)
        posterior = root_mass(self.code[state])**2
        return np.einsum("ij,jag->iag", posterior, self.y)


def fit(train_bins, train_y, dev_x, seed=17):
    """The only per-trial input to the frozen controller is one unsigned byte."""
    if not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("Need a nonnegative 32-bit seed")
    dev = np.asarray(dev_x)
    if dev.dtype != np.uint8 or dev.ndim != 2 or min(dev.shape) < 1:
        raise ValueError("Need calibration bytes (episodes, trials)")
    start = perf_counter()
    bins, y = F.training_data(train_bins, train_y)
    model = Belief(bins, y, seed)
    train_seconds = perf_counter()-start
    start = perf_counter()
    state = model.initial(len(dev))
    for tok in dev.T:
        state = model.step(state, tok)
    scores = model.decode(state)
    decisions = scores.argmax(1)
    inference_seconds = perf_counter()-start
    if state.nbytes != len(dev)*2 or not np.isfinite(scores).all():
        raise ValueError("Bad projection or decision state")
    return dict(seed=int(seed), decisions=decisions, scores=scores, state=state,
                writes=int(dev.size), action_tables=len(dev), bytes=2, states=model.size,
                shared_array_bytes=model.shared_bytes, train_seconds=train_seconds,
                inference_seconds=inference_seconds, seconds=train_seconds+inference_seconds)


def predict(train_bins, train_y, dev_x, seed=17):
    return fit(train_bins, train_y, dev_x, seed=seed)["scores"]


def run(which):
    start = perf_counter()
    archive = C.OUT/f"filter_{which}.json"
    previous = json.loads(archive.read_text())
    train, a = F._archive(which, "train")
    dev, b = F._archive(which, "dev")
    if (previous["inputs"] != [a, b] or previous["source"] != C.F.sha(F.__file__)
            or np.intersect1d(train["seed"], dev["seed"]).size):
        raise ValueError("Unexpected filter comparison inputs")
    bins = C.F.bins(train).reshape(-1, 16)
    stream = C.tokens(dev)
    fits = {str(s): fit(bins, train["success"].reshape(-1, 16, 5), stream, s) for s in F.SEEDS}
    y = dev["success"].reshape(len(stream), 16, 5)
    raw, best, hashes = F._baselines(which, dev, y)
    for seed, row in fits.items():
        np.testing.assert_array_equal(row.pop("scores").argmax(1), row["decisions"])
        raw["belief_"+seed] = F._rates(y, row["decisions"])
        row["decisions"] = row["decisions"].tolist()
        row["state"] = row["state"].tolist()
    raw["belief"] = np.mean([raw["belief_"+str(s)] for s in F.SEEDS], axis=0)
    for k in ("prototype", "support"):
        raw[k] = np.asarray(previous["scores"][k]["families"])
    for k in ("recent", best, "causal", "full", "gru", "prototype", "support"):
        raw["belief_minus_"+k] = raw["belief"]-raw[k]
    raw["ceiling_minus_belief"] = raw["ceiling"]-raw["belief"]
    if np.any(raw["ceiling_minus_belief"] < -1e-12):
        raise RuntimeError("Invalid factual ceiling")
    scores = C.summarize(raw)
    result = dict(source=C.F.sha(__file__), filters=C.F.sha(archive), archives=hashes, surface=which,
                  inputs=[a, b], fits=fits, scores=scores, seconds=perf_counter()-start,
                  protocol=C.F.sha(C.OUT/"filter_belief.md"), best_archived_fixed=best, numpy=np.__version__,
                  bootstrap=dict(seed=191223, draws=20000, families=48, siblings=6, goals=5),
                  excludes_ten_point_gain=bool(raw["ceiling_minus_belief"].mean() < .10-1e-12))
    for k in ("belief", "belief_minus_causal", "belief_minus_full", "ceiling_minus_belief"):
        print(which, k, round(scores[k]["mean"]*100, 2), np.round(np.array(scores[k]["ci"])*100, 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", choices=("constant", "patches", "both"), default="both", nargs="?")
    args = parser.parse_args()
    for which in ("constant", "patches") if args.surface == "both" else (args.surface,):
        output = C.OUT/f"filter_belief_{which}.json"
        if output.exists():
            raise FileExistsError(output)
        payload = json.dumps(run(which), allow_nan=False)+"\n"
        with output.open("x") as f:
            f.write(payload)


if __name__ == "__main__":
    main()
