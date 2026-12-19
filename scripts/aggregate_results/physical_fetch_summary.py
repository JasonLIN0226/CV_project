"""Two-byte calibration controls for the original eight-record FetchSlide load stream."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from scripts.aggregate_results import physical_fetch_load as L

C, F, OUT = L.C, L.F, L.C.OUT
LOCK = OUT/"summary_train.json"
REPORT = OUT/"summary_controls.json"
WIDTHS = tuple(product((.35, .7, 1.4), (.5, 1., 2.)))
SPLITS = (0, 6, 8, 10)
COUNT = np.arange(9)
OFFSET = np.cumsum(np.r_[0, 9*(7*COUNT+1)*(7*(8-COUNT)+1)])


def provenance():
    files = [Path(__file__), Path(L.__file__), Path(C.__file__), Path(F.__file__),
             OUT/"load.md", OUT/"summary.md", OUT/"load_train.json"]
    return {f.name:F.sha(f) for f in files}


def pack(n, low, high, side):
    n, low, high, side = [np.asarray(t, int) for t in (n, low, high, side)]
    if np.any((n < 0)|(n > 8)|(low < 0)|(low > 7*n)|(high < 0)|(high > 7*(8-n))|
              (side < 0)|(side > 8)):
        raise ValueError("Impossible signature")
    return (OFFSET[n]+9*(low*(7*(8-n)+1)+high)+side).astype(np.uint16)


def unpack(code):
    code = np.asarray(code).astype(int)
    if np.any((code < 0)|(code >= OFFSET[-1])):
        raise ValueError("Invalid address")
    n = np.searchsorted(OFFSET[1:], code, side="right")
    z, side = np.divmod(code-OFFSET[n], 9)
    low, high = np.divmod(z, 7*(8-n)+1)
    return n, low, high, side


def accumulate(tokens, split):
    state = np.zeros(len(tokens), np.uint16)
    for t in tokens.T:
        n, low, high, side = unpack(state)
        small = (t >> 4) < split
        axial = (t & 15) >> 1
        state = pack(n+small, low+axial*small, high+axial*~small, side+(t & 1))
    return state


def rank(tokens, utility, cover=False):
    """Earliest maximizing pair among old-old, old-new and old-new."""
    if tokens.shape[1] < 2 or tokens.dtype != np.uint8:
        raise ValueError("Two or more one-byte probes required")
    mem = tokens[:, :2].copy()
    choices = np.asarray([[0,1],[0,2],[1,2]])
    for t in tokens[:, 2:].T:
        group = np.column_stack((mem, t))
        pair = group[:, choices]
        values = utility[pair]
        score = values.max(2).mean(2) if cover else values.mean((2, 3))
        mem = pair[np.arange(len(pair)), score.argmax(1)]
    return mem


def prior_and_single(model):
    q = model.predict(np.arange(256, dtype=np.uint8)[:, None])
    prior = model.predict(np.zeros((1, 0), np.uint8))[0].argmax(0)
    return q, prior


def empirical(model, bins, y):
    q, prior = prior_and_single(model)
    token = bins+16*np.arange(16)
    chosen = q.argmax(1)[token]
    reward = y[np.arange(len(y))[:, None, None], chosen, np.arange(15)]
    default = y[:, prior, np.arange(15)]
    totals = np.zeros((256, 2, 15), float)
    np.add.at(totals[:, 0], token, reward)
    np.add.at(totals[:, 1], token, np.broadcast_to(default[:, None], reward.shape))
    return np.bincount(token.ravel(), minlength=256), totals


def calibrate(model, samples, totals):
    q, prior = prior_and_single(model)
    estimates = np.stack([q.max(1), q[:, prior, np.arange(15)]], axis=1)
    fixed = (totals+16*estimates)/(samples[:, None, None]+16)
    return dict(predicted_gain=estimates[:, 0]-estimates[:, 1],
                calibrated_gain=fixed[:, 0]-fixed[:, 1], calibrated_success=fixed[:, 0])


def crossed(bins, schedules, split):
    mask = np.zeros((16, len(schedules)), int)
    mask[schedules, np.arange(len(schedules))[:, None]] = 1
    assert (mask.sum(0) == 8).all()
    small = mask.copy()
    small[split:] = 0
    side = (bins % 2) @ mask
    low = (bins//2) @ small
    high = (bins//2) @ (mask-small)
    return pack(small.sum(0), low, high, side)


class Table:
    def __init__(self, bins, schedules, y, split):
        ids = crossed(bins, schedules, split)
        unique, idx, count = np.unique(ids.ravel(), return_inverse=True, return_counts=True)
        design = csr_matrix((np.ones(idx.size), (idx, np.repeat(np.arange(len(y)), ids.shape[1]))),
                            shape=(len(unique), len(y)))
        self.key = unpack(unique)
        self.responses = np.column_stack([design @ y.reshape(len(y), -1).astype(float), count])
        self.size = sum(t.nbytes for t in self.key)+self.responses.nbytes

    def query(self, states, widths, fallback=None):
        unique, back = np.unique(states, return_inverse=True)
        n, low, high, sign = unpack(unique)
        m, a, b, d = self.key
        result = np.empty((len(widths), len(unique), 16, 15), float)
        spare = np.zeros(len(unique), bool)
        for k in np.unique(n):
            r, s = n == k, m == k
            if not s.any():
                spare[r] = True
                continue
            ax = ((low[r,None]-a[s])**2/max(1, k)+(high[r,None]-b[s])**2/max(1, 8-k))
            drift = (sign[r,None]-d[s])**2
            table = self.responses[s]
            for j, (dx, dy) in enumerate(widths):
                e = ax/(2*dx**2)+drift/(2*dy**2)
                post = np.exp(e.min(1, keepdims=True)-e) @ table
                result[j,r] = (post[:, :-1]/post[:, -1:]).reshape(-1, 16, 15)
        if spare.any():
            if fallback is None:
                raise ValueError("Missing scalar responses")
            code = pack(0, 0, low[spare]+high[spare], sign[spare])
            result[:, spare] = fallback.query(code, widths)[0]
        return result[:, back], int(spare[back].sum())


def outcomes(y, p):
    return np.take_along_axis(y, p[:, None], axis=1)[:, 0]


def fit(a):
    sums = np.zeros((256, 2, 15))
    samples = np.zeros(256, int)
    cv = np.zeros((3, len(SPLITS), len(WIDTHS)))
    fallback = np.zeros((3, len(SPLITS)), int)
    names = ("dx", "end", "success", "recent", "sequence")
    for fold in range(3):
        held = np.arange(len(a["seed"]))//32 == fold
        sub, val = ({k:a[k][mask] for k in names} for mask in (~held, held))
        bins, _, y = L.inputs(sub, sub, True)
        v, tokens, target = L.inputs(sub, val, True)
        model = L.Forecast(bins, y)
        num, total = empirical(model, v, target)
        samples += num
        sums += total
        for i, split in enumerate(SPLITS):
            table = Table(bins, sub["sequence"][:, :8], y, split)
            if split == 0:
                scalar = table
            predictions, fallback[fold,i] = table.query(accumulate(tokens, split), WIDTHS, scalar)
            cv[fold,i] = [outcomes(target, p).mean() for p in predictions.argmax(2)]
    assert samples.sum() == 96*9*16
    bins, _, y = L.inputs(a, a, True)
    utility = calibrate(L.Forecast(bins, y), samples, sums)
    configs = {}
    for name, first, last in [("scalar", 0, 1), ("two_regime", 1, 4)]:
        scores = cv[:, first:last].mean(0)
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        configs[name] = {"split":SPLITS[first+i], "widths":WIDTHS[j], "score":scores[i,j]}
    return dict(configs=configs, utility={k:v.tolist() for k,v in utility.items()}, support=samples.tolist(),
                splits=SPLITS, widths=WIDTHS, cv=cv.tolist(), fallbacks=fallback.tolist())


def train():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    start = perf_counter()
    sources = provenance()
    a = L.data("train")
    result = fit(a)
    if sources != provenance():
        raise ValueError("Changed source")
    record = dict(sources=sources, config=result, seconds=perf_counter()-start, numpy=np.__version__)
    with LOCK.open("x") as f:
        json.dump(record, f, allow_nan=False)
    print("training", result["configs"], record["seconds"])


def evaluate():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    start = perf_counter()
    paths = [LOCK, OUT/"load_controls.json", OUT/"load_dev.json"]
    sources = {**provenance(), **{p.name:F.sha(p) for p in paths}}
    lock = json.loads(LOCK.read_text())
    assert lock["sources"] == provenance()
    base = json.loads(paths[1].read_text())
    assert base["source"] == F.sha(L.__file__) and base["protocol"] == F.sha(OUT/"load.md")
    row = base["results"]["both"]
    a, b = L.data("train"), L.data("dev")
    assert not np.intersect1d(a["seed"], b["seed"]).size
    bins, _, train_y = L.inputs(a, a, True)
    _, x, y = L.inputs(a, b, True)
    assert x.shape == (432, 8)
    model = L.Forecast(bins, train_y)
    reference = row["logs"]["causal"]
    frozen = model.predict(np.asarray(reference["memory"], np.uint8)).argmax(1)
    np.testing.assert_array_equal(frozen, reference["decisions"])
    metrics, logs = {}, {}
    reward = outcomes(y, frozen)

    def record(name, decisions):
        value = outcomes(y, decisions)
        metrics[name] = value.reshape(48, -1).mean(1)
        metrics["causal_minus_"+name] = (reward.astype(float)-value).reshape(48, -1).mean(1)
        metrics["causal_gained_"+name] = (reward & ~value).reshape(48,-1).mean(1)
        metrics["causal_lost_"+name] = (~reward & value).reshape(48,-1).mean(1)
        np.testing.assert_allclose(metrics["causal_gained_"+name]-metrics["causal_lost_"+name],
                                   metrics["causal_minus_"+name], atol=1e-12)

    best = row["best"]
    for name in ["causal", "recent", "full", best]:
        record(name, np.asarray(row["logs"][name]["decisions"]))
        np.testing.assert_allclose(metrics[name], row["metrics"][name]["families"], atol=1e-12)
    config = lock["config"]
    keys = []
    for name in ["predicted_gain", "calibrated_gain", "calibrated_success", "calibrated_coverage"]:
        tic = perf_counter()
        keys.append(name)
        table = np.asarray(config["utility"]["calibrated_gain" if name == "calibrated_coverage" else name])
        state = rank(x, table, name=="calibrated_coverage")
        assert state.nbytes == 2*len(x)
        decisions = model.predict(state).argmax(1)
        logs[name] = dict(memory=state.tolist(), decisions=decisions.tolist(), bytes=2,
                          shared_extra_bytes=table.nbytes, seconds=perf_counter()-tic, calls_per_request=1)
        record(name, decisions)
    top = max(keys, key=lambda k:metrics[k].mean())
    for name, options in config["configs"].items():
        tic = perf_counter()
        split = options["split"]
        table = Table(bins, a["sequence"][:, :8], train_y, split)
        if not split:
            scalar = table
        setup = perf_counter()-tic
        tic = perf_counter()
        state = accumulate(x, split)
        assert state.nbytes == 2*len(x)
        predictions, fallback = table.query(state, [options["widths"]], scalar)
        decisions = predictions[0].argmax(1)
        logs[name] = dict(memory=state.tolist(), decisions=decisions.tolist(), bytes=2, fallback=fallback,
                          shared_bytes=table.size+(scalar.size if split else 0), setup_seconds=setup,
                          seconds=perf_counter()-tic, calls_per_request=1)
        record(name, decisions)
    strongest = max([best, *logs], key=lambda k:metrics[k].mean())
    metrics["lead"] = metrics["causal_minus_"+strongest]
    metrics["original_lead"] = metrics["causal_minus_"+best]
    metrics["control_change"] = metrics[strongest]-metrics[best]
    metrics["best_pair_change"] = metrics[top]-metrics[best]
    assert sources == {**provenance(), **{p.name:F.sha(p) for p in paths}}
    report = dict(sources=sources, original=best, best_rank=top, strongest=strongest, logs=logs,
                  metrics=C.summarize(metrics), numpy=np.__version__, seconds=perf_counter()-start,
                  family_count=48, seed=191223, draws=20000)
    with REPORT.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("best", strongest, report["seconds"])
    for k in ["causal", best, *logs, "lead", "control_change", "best_pair_change"]:
        v = report["metrics"][k]
        print(k, np.round(100*np.asarray([v["mean"], *v["ci"]]), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    args = parser.parse_args()
    train() if args.phase == "train" else evaluate()
