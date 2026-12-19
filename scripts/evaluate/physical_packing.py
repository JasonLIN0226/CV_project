"""E4 eight-station replay with matched packed records and an addressed-storage bound."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_budget as b

q, st, e4 = b.q, b.st, b.e4
PROTOCOL = "fa734e642e30f0be9ad2ddaace4d04a09ab063631bdb67c2898b42b6a701b59c"
BUDGET = "3bc2990081d0d4f7d399402309f8d220dcc2bd40485eeb617358497ddbbbd651"
PRIOR = "28fcf09c6917dc2a9eeb4aed35e183f5b8d7794c6c553b9998ebc733ee44af58"
STREAM, COMMIT = "round_each_step", "round_at_boundary"


def pack3(codes):
    if codes.ndim != 2 or codes.shape[1] != 16 or codes.dtype != np.uint8 or (codes > 7).any():
        raise ValueError("Expected sixteen three-bit fields per row")
    bits = (codes[..., None] >> np.array([2, 1, 0], np.uint8)) & 1
    return np.packbits(bits.reshape(len(codes), 48), axis=1, bitorder="big")


def unpack3(buf):
    if buf.ndim != 2 or buf.shape[1] != 6 or buf.dtype != np.uint8:
        raise ValueError("Expected six bytes per station")
    bits = np.unpackbits(buf, axis=1, bitorder="big").reshape(len(buf), 16, 3)
    return bits @ np.array([4, 2, 1], np.uint8)


def responses(deltas, low, high):
    if (deltas.ndim != 3 or deltas.shape[-1] != 16 or low.shape != (16,) or high.shape != (16,)
            or (low > 0).any() or (high < 0).any() or not np.isfinite([low, high]).all()
            or not np.isfinite(deltas).all()):
        raise ValueError("Invalid training calibration or transition")
    scale = np.maximum((high-low)/7, 1.e-12)
    zero = np.clip(np.rint(-low/scale), 0, 7)

    def write(x):
        return pack3(np.clip(np.rint(x/scale)+zero, 0, 7).astype(np.uint8))

    def read(buf):
        return (unpack3(buf)-zero)*scale

    buf = write(np.zeros((len(deltas), 16)))
    for step in range(deltas.shape[1]):
        buf = write(read(buf) + deltas[:, step])
    active, byte_book = e4.stream(deltas, 16, 8, low, high)
    packed = {STREAM: buf, COMMIT: write(active)}
    for data in packed.values():
        if data.nbytes != 6*len(deltas) or not np.array_equal(write(read(data)), data):
            raise ValueError("Invalid committed state")
    books = dict(three_bit=dict(scale=scale.tolist(), zero=zero.tolist(),
                                parameter_bytes=scale.nbytes + zero.nbytes),
                 eight_bit=byte_book)
    return packed, {k: read(v) for k, v in packed.items()}, books


def top_two(gains):
    """Expected sum of two largest integer gains for independent uniform siblings."""
    if (gains.ndim != 4 or not 2 <= gains.shape[1] <= 8 or not 1 <= gains.shape[2] <= 6
            or gains.dtype.kind not in "iu" or (gains < 0).any() or (gains > 5).any()):
        raise ValueError("Expected group, station, sibling, seed counts in [0, 5]")
    groups, stations, siblings, seeds = gains.shape
    denominator = siblings**stations
    total = np.zeros((groups, seeds), np.int64)
    for threshold in range(1, 6):
        above = (gains >= threshold).sum(axis=2)
        none, one = np.ones_like(total), np.zeros_like(total)
        for count in above.transpose(1, 0, 2):
            below = siblings-count
            none, one = none*below, one*below + none*count
        total += 2*(denominator-none) - one
    return total / denominator


def estimate(group_seed):
    if group_seed.shape != (4, 3) or not np.isfinite(group_seed).all():
        raise ValueError("Expected four groups and three seeds")
    return dict(interval=q.bootstrap(group_seed), by_seed=group_seed.mean(0).tolist(),
                by_group=group_seed.mean(1).tolist())


def counts(x):
    if x.shape != (192, 5, 3) or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected binary outcomes on the development panel")
    return x.reshape(4, 8, 6, 5, 3).sum(axis=3, dtype=np.int64)


def report(scores, ceiling, disagree):
    c = counts(np.broadcast_to(ceiling[..., None], (192, 5, 3)))
    r = counts(scores["recent"])
    upper = (r.sum(1).mean(1) + top_two(c-r))/40
    values = {k: counts(x).mean((1, 2))/5 for k, x in scores.items()}
    best = c.mean((1, 2))/5
    crude = values["recent"] + .25
    if np.any(upper > np.minimum(best, crude)+1.e-12):
        raise ValueError("Addressed upper bound exceeds a relaxation")
    sizes = {"byte8": 64, "nibble16": 64, STREAM: 48, COMMIT: 7*6+16+6}
    controls = {}
    for key, size in sizes.items():
        gap = c-counts(scores[key])
        if (gap < 0).any() or size > 64:
            raise ValueError("Invalid factual ceiling or budget")
        controls[key] = dict(peak_bytes=size, success=estimate(values[key]),
                             ceiling_minus_control=estimate(best-values[key]),
                             control_minus_bound=estimate(values[key]-upper),
                             excludes_margin=bool(10*gap.sum() < 5*gap.size))
    return dict(recent=estimate(values["recent"]), full=estimate(values["full"]),
                ceiling=estimate(best), two_address_upper=estimate(upper), recent_plus_quarter=estimate(crude),
                controls=controls, boundary_minus_each_step=estimate(values[COMMIT]-values[STREAM]),
                action_disagreement=estimate(counts(disagree).mean((1, 2))/5),
                excludes_margin=any(x["excludes_margin"] for x in controls.values()))


def previous(args, dest):
    b.checked(dest/"protocol.md", PROTOCOL)
    b.checked(Path(b.__file__), BUDGET)
    old = dest.parent/"physical_budget_20261213"
    prior = b.checked(old/"budget_26503455.json", PRIOR)
    rows, labels, choices, ceiling, anchors, archive = b.replay(args, old)
    if prior["anchors"] != anchors or prior["source"] != archive["source"] or prior["archive"] != b.ARCHIVE:
        raise ValueError("Changed development archive")
    ref = archive["results"]["8"]
    if ref["families"] != 4 or ref["distractor_pushes"] != 21:
        raise ValueError("Changed station groups")
    file = args.work/prior["choice_file"]
    b.checked(file, prior["choices"])
    with np.load(file, allow_pickle=False) as saved:
        for k in ("full", "recent"):
            np.testing.assert_array_equal(choices[k], saved[k])
        for k in ("byte8", "nibble16"):
            choices[k] = saved[k]
    scores = {k: b.evaluate(ids, labels[st.TRAIN:]) for k, ids in choices.items()}
    for k in ("byte8", "nibble16"):
        row = ref["late_target"][k]
        if row["peak_bytes"] != 64 or row["outcomes_model_calls"] != 1:
            raise ValueError("Changed single-call reference")
        for name, x in (("success", scores[k]), ("ceiling_minus_control", ceiling[..., None]-scores[k]),
                        ("early_half16_minus_control", scores["half16"]-scores[k])):
            np.testing.assert_allclose(q.bootstrap(x.reshape(4, -1)), row[name], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(scores[k].mean((0, 1)), row["by_seed"], rtol=0, atol=1.e-12)
    return rows, labels, choices, ceiling, archive


def main():
    args = q.arguments()
    if args.smoke or args.workers != 1 or not __debug__:
        raise ValueError("Use the single-worker development replay")
    job = os.environ["SLURM_JOB_ID"]
    dest = args.base/"runs"/"physical_packing_20261213"
    output = dest/f"packing_{job}.json"
    file = args.work/f"packing_choices_{job}.npz"
    if output.exists() or file.exists():
        raise FileExistsError("Preserve earlier results")
    rows, labels, choices, ceiling, archive = previous(args, dest)
    start = time.perf_counter()
    seq = [e4.increments(r) for r in rows]
    length = max(map(len, seq))
    deltas = np.stack([np.pad(x, ((0, length-len(x)), (0, 0))) for x in seq])
    train = deltas[:st.TRAIN].cumsum(1)
    low, high = np.minimum(train.min((0, 1)), 0), np.maximum(train.max((0, 1)), 0)
    packed, states, books = responses(deltas, low, high)
    if books["eight_bit"] != archive["codebooks"]["byte16"]:
        raise ValueError("Changed training ranges")
    timing = dict(response_seconds=time.perf_counter()-start)
    for key in (STREAM, COMMIT):
        start = time.perf_counter()
        x = np.stack([e4.features(row, z) for row, z in zip(rows, states[key])])
        timing[key+"_feature_seconds"] = time.perf_counter()-start
        choices[key], timing[key] = e4.train(x, labels)
        if any(s["output_bytes_per_station"] != 640 for s in timing[key]):
            raise ValueError("Changed outcome-model output")
    scores = {k: b.evaluate(ids, labels[st.TRAIN:]) for k, ids in choices.items()}
    disagree = (choices[STREAM] != choices[COMMIT]).transpose(1, 2, 0)
    result = report(scores, ceiling, disagree)
    stored = {**choices, **{"packed_"+k: v for k, v in packed.items()}}
    with file.open("xb") as f:
        np.savez_compressed(f, **stored)
    with np.load(file, allow_pickle=False) as saved:
        for k, x in stored.items():
            np.testing.assert_array_equal(x, saved[k])
    result.update(job=job, protocol=PROTOCOL, code=q.sha(Path(__file__)), source=archive["source"],
                  archive=b.ARCHIVE, prior=PRIOR, choices=q.sha(file), choice_file=file.name,
                  seeds=st.SEEDS, groups=4, stations=8, siblings=6, draws=20000, bootstrap_seed=12012,
                  model_calls=1, output_bytes=640, new_simulator_steps=0, codebooks=books, timing=timing)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["boundary_minus_each_step"]))


if __name__ == "__main__":
    main()
