"""Exploratory one-call physical response controls under a 24-byte total cap."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_budget as b

q, st, e4 = b.q, b.st, b.e4
PROTOCOL = "f7d2560f15aeaaa85e25d655e8d1960c7c2a95fc71345087ef84ef9d90485277"
PRIOR = "28fcf09c6917dc2a9eeb4aed35e183f5b8d7794c6c553b9998ebc733ee44af58"
ARMS = ("six_bit", "selected12")


def pack6(codes):
    if codes.ndim != 2 or codes.shape[1] != 16 or codes.dtype != np.uint8 or (codes > 63).any():
        raise ValueError("Expected 16 unsigned six-bit fields")
    a, b1, c, d = codes.reshape(-1, 4).T
    return np.column_stack(((a << 2) | (b1 >> 4), (b1 << 4) | (c >> 2), (c << 6) | d)).reshape(-1, 12)


def unpack6(buf):
    if buf.ndim != 2 or buf.shape[1] != 12 or buf.dtype != np.uint8:
        raise ValueError("Expected twelve packed bytes per station")
    x, y, z = buf.reshape(-1, 3).T
    return np.column_stack((x >> 2, ((x & 3) << 4) | (y >> 4),
                            ((y & 15) << 2) | (z >> 6), z & 63)).reshape(-1, 16)


def stream(deltas, low, high, indices, bits):
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu"
            or (bits, len(indices)) not in ((6, 16), (8, 12))
            or not np.array_equal(indices, np.unique(indices))
            or list(indices[:3]) != [0, 1, 2] or indices[-1] != 15):
        raise ValueError("Require a 96-bit response with pose and denominator")
    indices = indices.astype(np.uint8, copy=False)
    limit = 2**bits-1
    scale = np.maximum((high[indices]-low[indices])/limit, 1.e-12)
    zero = np.clip(np.rint(-low[indices]/scale), 0, limit)
    if not np.isfinite([scale, zero]).all():
        raise ValueError("Nonfinite calibration")

    def write(values):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite response update")
        codes = np.clip(np.rint(values/scale)+zero, 0, limit).astype(np.uint8)
        return pack6(codes) if bits == 6 else codes

    def read(buf):
        return ((unpack6(buf) if bits == 6 else buf) - zero)*scale

    buf = write(np.zeros((len(deltas), len(indices))))
    for step in range(deltas.shape[1]):
        buf = write(read(buf) + deltas[:, step, indices])
    if buf.nbytes != 12*len(deltas) or not np.array_equal(buf, write(read(buf))):
        raise ValueError("Incorrect response size or round trip")
    book = dict(bits=bits, indices=indices.tolist(), scale=scale.tolist(), zero=zero.tolist(),
                calibration_bytes=scale.nbytes+zero.nbytes, mask_bytes=0 if bits == 6 else indices.nbytes)
    return read(buf), book


def features(rows, states, indices):
    def one(row, stored):
        decoded = np.zeros(16)
        decoded[indices] = stored
        vector = e4.features(row, decoded)
        return np.r_[vector[:-16], vector[-16:][indices]]

    x = np.stack([one(r, z) for r, z in zip(rows, states)])
    if len(rows) != len(states) or not np.isfinite(x).all():
        raise ValueError("Invalid response features")
    return x


def increments(rows):
    raw = [e4.increments(r) for r in rows]
    length = max(map(len, raw))
    return np.stack([np.pad(x, ((0, length-len(x)), (0, 0))) for x in raw])


def training(args, source):
    families = b.checked(args.out / "multi_families.json", source)
    seeds = families["train"]["seeds"]
    if len(set(seeds)) != 128 or len(seeds) != 128 or set(seeds) & set(families["dev"]["seeds"]):
        raise ValueError("Unexpected training families")
    plan = b.checked(args.out / "plan.json", "3bbbf8aa00d5124439712d39e04baf61a6e236258e6eea5c89f10d9addadf834")
    plan["tolerance_degrees"] = 4
    rows, outcomes = [], []
    for seed in seeds:
        for j in range(6):
            with np.load(args.work / "multi" / str(seed) / f"query-{j}.npz") as raw:
                if int(raw["factual"]) != j or len(raw["observed"]) != 1 + len(raw["commands"]):
                    raise ValueError("Unexpected training prefix")
                rows.append(dict(observed=raw["observed"], commands=raw["commands"]))
                outcomes.append(raw["branches"][j])
    factual = np.stack(outcomes)
    if not np.isfinite(factual).all():
        raise ValueError("Nonfinite factual training branch")
    return rows, q.score_turn(factual[..., 3], factual[..., 6].astype(bool), plan)[1].astype(float)


def choose_mask(importances):
    if importances.shape != (3, 16) or not np.isfinite(importances).all() or (importances < 0).any():
        raise ValueError("Invalid training importances")
    ranking = np.argsort(-importances.mean(0)[3:15], kind="stable")[:8] + 3
    return np.sort(np.r_[0, 1, 2, ranking, 15]).astype(np.uint8)


def select(rows, labels):
    if len(rows) != st.TRAIN or labels.shape != (st.TRAIN, 16, 5) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Only the 768 factual training rows may select the mask")
    start = time.perf_counter()
    deltas = increments(rows)
    prefix = deltas.cumsum(1)
    low, high = np.minimum(prefix.min((0, 1)), 0), np.maximum(prefix.max((0, 1)), 0)
    z, book = e4.stream(deltas, 16, 8, low, high)
    x = features(rows, z, np.arange(16))
    timing = dict(calibration_seconds=time.perf_counter()-start)
    start = time.perf_counter()
    importance = []
    for seed in st.SEEDS:
        model = e4.ExtraTreesRegressor(n_estimators=192, max_features=1., min_samples_leaf=2,
                                       n_jobs=1, random_state=seed)
        model.fit(x, labels.reshape(st.TRAIN, -1))
        importance.append(model.feature_importances_[-16:])
    indices = choose_mask(np.stack(importance))
    timing["mask_fit_seconds"] = time.perf_counter()-start
    audit = dict(by_seed=np.stack(importance).tolist(), mean=np.mean(importance, axis=0).tolist(),
                 indices=indices.tolist(), timing=timing)
    return low, high, indices, z[:, indices], book, audit


def previous(args, prior, labels, ceiling, anchors):
    if anchors != prior["anchors"] or prior["model_calls"] != 1 or tuple(prior["seeds"]) != st.SEEDS:
        raise ValueError("Changed prior decision settings or F1 results")
    file = args.work / prior["choice_file"]
    if q.sha(file) != prior["choices"]:
        raise ValueError("Changed archived choices")
    sizes = {name: info["peak_bytes"] for name, info in prior["controls"].items()}
    with np.load(file) as saved:
        scores = {name: b.evaluate(saved[name], labels) for name in sizes}
    check = b.screen(scores, sizes, ceiling)
    if check["controls"] != prior["controls"] or check["budgets"][24] != prior["budgets"]["24"]:
        raise ValueError("Archived controls failed to reproduce")
    return {k: scores[k] for k in (*prior["budgets"]["24"]["legal"], "byte16")}


def compare(scores, ceiling):
    sizes = {name: 24 for name in ARMS}
    screen = b.screen(scores, sizes, ceiling)["controls"]
    contrasts = {}
    for name in ARMS:
        contrasts[name] = {}
        for ref in scores:
            if name == ref:
                continue
            diff = scores[name]-scores[ref]
            contrasts[name][ref] = dict(paired=b.paired(diff), by_seed=diff.mean((0, 1)).tolist())
    legal = [name for name in scores if name != "byte16"]
    best = max(legal, key=lambda k: scores[k].sum())
    gap = ceiling[..., None]-scores[best]
    verdict = dict(best=best, legal=legal, ceiling_minus_best=b.paired(gap),
                   stop_selector=bool(10*gap.sum() < gap.size))
    return dict(controls=screen, new_minus_control=contrasts, budget_24=verdict)


def main():
    args = q.arguments()
    if args.workers != 1 or args.smoke or not __debug__:
        raise ValueError("Use one CPU and the original development split")
    job = os.environ["SLURM_JOB_ID"]
    dest = args.base / "runs" / b.STUDY
    output = dest / f"precision_{job}.json"
    file = args.work / f"precision_choices_{job}.npz"
    if output.exists() or file.exists():
        raise FileExistsError("Preserve earlier results")
    b.checked(dest / "precision_protocol.md", PROTOCOL)
    prior = b.checked(dest / "budget_26503455.json", PRIOR)
    b.checked(Path(b.__file__), prior["code"])
    b.checked(dest / "protocol.md", prior["protocol"])
    archive = b.checked(dest.parent / "roadmap_20261212" / "e4_26431896.json", prior["archive"])
    b.checked(Path(e4.__file__), archive["code"])
    train, targets = training(args, prior["source"])
    low, high, mask, expected, book, audit = select(train, targets)
    print("Training-only mask fixed", audit, flush=True)
    if book != prior["codebooks"]["byte16"]:
        raise ValueError("Calibration differs from original training prefixes")
    rows, labels, _, ceiling, anchors, _ = b.replay(args, dest)
    np.testing.assert_array_equal(labels[:st.TRAIN], targets)
    for first, second in zip(train, rows[:st.TRAIN]):
        for field in first:
            np.testing.assert_array_equal(first[field], second[field])
    scores = previous(args, prior, labels[st.TRAIN:], ceiling, anchors)
    deltas = increments(rows)
    choices, timing, books = {}, {}, {}
    for name, indices, bits in ((ARMS[0], np.arange(16), 6), (ARMS[1], mask, 8)):
        start = time.perf_counter()
        states, books[name] = stream(deltas, low, high, indices, bits)
        if bits == 8:
            np.testing.assert_array_equal(states[:st.TRAIN], expected)
        x = features(rows, states, indices)
        timing[name] = dict(feature_seconds=time.perf_counter()-start)
        choices[name], timing[name]["seeds"] = e4.train(x, targets)
        scores[name] = b.evaluate(choices[name], labels[st.TRAIN:])
    results = compare(scores, ceiling)
    with file.open("xb") as f:
        np.savez_compressed(f, **choices)
    with np.load(file) as saved:
        for name in ARMS:
            np.testing.assert_array_equal(saved[name], choices[name])
    result = dict(job=job, protocol=PROTOCOL, prior=PRIOR, source=prior["source"], code=q.sha(Path(__file__)),
                  choices=q.sha(file), choice_file=file.name, seeds=st.SEEDS, anchors=anchors, training_mask=audit,
                  codebooks=books, timing=timing, paired_families=16, draws=20000, bootstrap_seed=12012,
                  model_calls=1, output_bytes=640, bytes_per_station=12, wider_reference="byte16",
                  prior_controls={name: prior["controls"][name] for name in scores if name not in ARMS},
                  **results)
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(results["controls"], indent=2))
    print(json.dumps(results["budget_24"], indent=2))


if __name__ == "__main__":
    main()
