"""E4 development screen varying only persistent bytes in the two-station replay."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_roadmap_e4 as e4

q, st = e4.q, e4.st
STUDY = "physical_budget_20261213"
PROTOCOL = "ae72e3f4d466939ed0b483b32804ad5b5e469cd2d054b50e2745ace347e8946b"
ARCHIVE = "39d2baf7250398ddba8ca21ddc27d906aa29b49df890aed3d0f5b1cb62b28437"
CAPS = (24, 48, 96, 192)
FIXED = {1: (0,), 2: (0, 19), 4: (0, 19, 40, 80)}
HYBRID = {"byte_head": (8, 4), "byte_tail": (4, 8)}


def records(row, rule, slots):
    p, a = row["observed"], row["commands"]
    n = len(p) - 4
    if n <= 80 or len(a) != len(p) - 1:
        raise ValueError("Incomplete historical prefix")
    buf = np.zeros((slots, 6), dtype=np.float32)
    if rule == "fixed":
        times = FIXED[slots]
    elif rule in ("fixed19", "fixed80") and slots == 1:
        times = (int(rule[5:]),)
    elif rule not in ("fifo", "coverage"):
        raise ValueError("Unknown record schedule")
    for t in range(n):
        if rule == "fifo":
            buf[:-1] = buf[1:]
            pos = -1
        elif rule == "coverage":
            if t == 0:
                pos = 0
            elif t & (t-1):
                continue
            else:
                if slots > 1:
                    buf[1:-1] = buf[2:]
                pos = -1
        else:
            if t not in times:
                continue
            pos = times.index(t)
        buf[pos] = (*p[t], *(a[t-1] if t else (256., 256.)), t)
    if buf.nbytes != 24*slots or not (np.diff(buf[:, 5]) > 0).all() or not np.isfinite(buf).all():
        raise ValueError("Invalid record buffer")
    return buf


def record_features(row, buf):
    p, a = row["observed"][-4:], row["commands"][-4:]
    feats = np.zeros((max(2, len(buf)), 7))
    for i, item in enumerate(buf):
        r = q.basis(item[2])
        feats[i] = np.r_[1., r @ (p[-1, :2]-item[:2]), q.sim.wrap(p[-1, 2]-item[2]),
                         r @ (item[3:5]-item[:2]), item[5]]
    return np.r_[e4.temporal_features(p, a)[0], feats.ravel()]


def mixed_stream(deltas, bits, low, high):
    """Pack the entire persistent state after every transition, including the first pose."""
    limit = np.repeat([2**b-1 for b in bits], 8)
    scale = np.maximum((high-low)/limit, 1.e-12)
    zero = np.clip(np.rint(-low/scale), 0, limit)
    split = bits[0]

    def write(values):
        x = np.clip(np.rint(values/scale) + zero, 0, limit)
        return np.hstack((e4.encode(x[:, :8], bits[0]), e4.encode(x[:, 8:], bits[1])))

    def read(buf):
        x = np.hstack((e4.decode(buf[:, :split], bits[0]), e4.decode(buf[:, split:], bits[1])))
        return (x-zero)*scale

    buf = write(np.zeros((len(deltas), 16)))
    for t in range(deltas.shape[1]):
        buf = write(read(buf) + deltas[:, t])
    if buf.nbytes != 12*len(deltas) or not np.isfinite(read(buf)).all() or not np.array_equal(buf, write(read(buf))):
        raise ValueError("Invalid 12-byte response")
    book = dict(bits=bits, scale=scale.tolist(), zero=zero.tolist(), parameter_bytes=scale.nbytes+zero.nbytes)
    return read(buf), book


def addressed(stored, recent, station):
    """Offline factorization of a public allocation. A single outcome model is queried at deployment."""
    if stored.shape != recent.shape or stored.shape[1] % 12 or station not in (0, 1):
        raise ValueError("Unpaired station allocation")
    address = np.arange(stored.shape[1]) // 6 % 2
    return np.where((address == station)[None, :, None], stored, recent)


def evaluate(ids, labels):
    if (ids.shape != (3, 192, 5) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 16
            or labels.shape != (192, 16, 5) or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Expected factual binary outcomes and the common 16 actions")
    return e4.outcomes(ids, labels)


def paired(x):
    return q.bootstrap(st.paired(x))


def screen(scores, sizes, ceiling):
    recent = scores["recent"]
    controls = {}
    for name, size in sizes.items():
        x = scores[name]
        gap = ceiling[..., None] - x
        if (not np.isin(x, [0, 1]).all() or not np.isin(gap, [0, 1]).all()
                or x.shape != (192, 5, 3) or size < 0):
            raise ValueError("Invalid bounded control or factual ceiling")
        controls[name] = dict(peak_bytes=size, success=paired(x), gain_over_recent=paired(x-recent),
                              by_seed=x.mean((0, 1)).tolist(), by_station=st.paired(x).mean((0, 2, 3, 4)).tolist(),
                              ceiling_minus_control=paired(gap), rules_out_margin=bool(10*gap.sum() < gap.size))
    budgets = {}
    for cap in CAPS:
        legal = [name for name, size in sizes.items() if size <= cap]
        best = max(legal, key=lambda name: scores[name].sum())
        witness = controls[best]
        budgets[cap] = dict(records=cap//24, legal=legal, best=best, success=witness["success"],
                            ceiling_minus_best=witness["ceiling_minus_control"],
                            stop_selector=witness["rules_out_margin"])
    return dict(controls=controls, budgets=budgets)


def checked(path, expected):
    if q.sha(path) != expected:
        raise ValueError(f"Changed protocol or archive {path}")
    return json.loads(path.read_text()) if path.suffix == ".json" else None


def replay(args, dest):
    checked(dest / "protocol.md", PROTOCOL)
    archive = checked(dest.parent / "roadmap_20261212" / "e4_26431896.json", ARCHIVE)
    checked(Path(e4.__file__), archive["code"])
    checked(args.out / "multi_families.json", archive["source"])
    checked(args.out / "plan.json", "3bbbf8aa00d5124439712d39e04baf61a6e236258e6eea5c89f10d9addadf834")
    f1 = checked(args.out / "stations_f1.json", "c6d7f5c931d31a40e6f0bf5fe5ad842e625888da52fa1201e757882a28fc08ec")
    checked(args.out / "stations_plan.json", f1["plan_sha256"])
    old = checked(args.out / "stations_open.json", "cf2430378270d1229006f26c9e4eecb1706f478ba68890ecdcf8780bb597c204")
    for script, sha in old["source_sha256"].items():
        checked(Path(__file__).with_name(script), sha)
    rows, plan, labels, _, _, intervention = st.data_and_tables(args)
    if (plan["tolerance_degrees"] != 4 or plan["action_steps"] != 32 or plan["recent_window"] != 4
            or plan["goals_degrees"] != [-30, -15, 0, 15, 30] or len(plan["candidate_offsets_px"]) != 16
            or tuple(archive["seeds"]) != st.SEEDS or labels.shape != (960, 16, 5)):
        raise ValueError("Changed task or outcome shape")
    rows = [{k: row[k] for k in ("observed", "commands")} for row in rows]
    with np.load(args.work / "stations" / "stations_choices.npz") as src:
        choices = {k: src[k] for k in ("recent", "full")}
        choices["half16"] = src["half"]
    y = labels[st.TRAIN:]
    scores = {k: evaluate(ids, y) for k, ids in choices.items()}
    ceiling = y.max(1)
    anchors = dict(intervention_gain=paired(q.state_gains(intervention)[2]), factual_ceiling=paired(ceiling),
                   full_minus_recent=paired(scores["full"]-scores["recent"]))
    for k, value in anchors.items():
        np.testing.assert_allclose(value, f1[k], rtol=0, atol=1e-12)
    for k in ("full", "recent"):
        np.testing.assert_allclose(paired(scores[k]), f1["by_arm"][k]["success"], rtol=0, atol=1e-12)
        anchors[k] = paired(scores[k])
    if min(anchors["intervention_gain"][0], anchors["full_minus_recent"][0]) < .15:
        raise ValueError("F1 no longer passes")
    return rows, labels, choices, ceiling, anchors, archive


def responses(rows, labels, choices, ceiling, archive, timing):
    raw = [e4.increments(row) for row in rows]
    length = max(map(len, raw))
    deltas = np.stack([np.pad(x, ((0, length-len(x)), (0, 0))) for x in raw])
    prefix = deltas[:st.TRAIN].cumsum(1)
    low, high = np.minimum(prefix.min((0, 1)), 0), np.maximum(prefix.max((0, 1)), 0)
    books, sizes = {}, {"recent": 0}
    for key in (*e4.FORMATS, *HYBRID):
        start = time.perf_counter()
        if key in e4.FORMATS:
            width, bits = e4.FORMATS[key]
            z, books[key] = e4.stream(deltas, width, bits, low, high)
            sizes[key] = 2*width*bits//8
            if books[key] != archive["codebooks"][key]:
                raise ValueError(f"Changed codebook for {key}")
        else:
            z, books[key] = mixed_stream(deltas, HYBRID[key], low, high)
            sizes[key] = 24
        x = np.stack([e4.features(r, state) for r, state in zip(rows, z)])
        timing[key] = dict(feature_seconds=time.perf_counter()-start)
        if key == "half16":
            original = np.stack([st.streamed(r["observed"], r["commands"], True) for r in rows])
            np.testing.assert_array_equal(z, original)
            np.testing.assert_allclose(x, np.stack([st.inputs(r, "half") for r in rows]), rtol=0., atol=1e-10)
            timing[key]["reused"] = "stations_choices.npz"
        else:
            choices[key], timing[key]["seeds"] = e4.train(x, labels)
        score = evaluate(choices[key], labels[st.TRAIN:])
        if key in e4.FORMATS:
            ref = archive["results"]["2"]["late_target"][key]
            if ref["peak_bytes"] != sizes[key] or ref["outcomes_model_calls"] != 1:
                raise ValueError("Changed control budget")
            for metric, value in (("success", paired(score)), ("by_seed", score.mean((0, 1))),
                                  ("ceiling_minus_control", paired(ceiling[..., None]-score))):
                np.testing.assert_allclose(value, ref[metric], rtol=0, atol=1e-12)
        print(key, float(score.mean()), sizes[key], flush=True)
    return books, sizes


def fit_records(rows, labels, choices, sizes, timing):
    for slots in (1, 2, 4, 8):
        rules = ["fifo"]
        if slots <= 4:
            rules += ["coverage", "fixed"]
        if slots == 1:
            rules += ["fixed19", "fixed80"]
        for rule in rules:
            key = f"{rule}_{slots}"
            start = time.perf_counter()
            buffers = [records(r, rule, slots) for r in rows]
            x = np.stack([record_features(r, item) for r, item in zip(rows, buffers)])
            timing[key] = dict(feature_seconds=time.perf_counter()-start)
            if slots <= 2:
                old = ("double_" + rule if slots == 2 else "fixed0" if rule == "fixed" else rule)
                for r, buf in zip(rows, buffers):
                    np.testing.assert_array_equal(st.slots(r["observed"], r["commands"], old, None), buf)
            ids, timing[key]["seeds"] = e4.train(x, labels)
            if slots <= 4:
                choices[key] = ids
                sizes[key] = 48*slots
            if slots == 1:
                for station in (0, 1):
                    name = f"{key}_{'AB'[station]}"
                    choices[name] = addressed(ids, choices["recent"], station)
                    sizes[name] = 24
            if rule == "fifo":
                name = f"global_fifo_{slots}"
                choices[name] = addressed(ids, choices["recent"], 1)
                sizes[name] = 24*slots
            print(key, flush=True)


def main():
    args = q.arguments()
    if args.workers != 1 or args.smoke or not __debug__:
        raise ValueError("Use the complete single-worker development replay")
    job = os.environ["SLURM_JOB_ID"]
    dest = args.base / "runs" / STUDY
    output = dest / f"budget_{job}.json"
    file = args.work / f"budget_choices_{job}.npz"
    if output.exists() or file.exists():
        raise FileExistsError("Preserve earlier development records")
    rows, labels, choices, ceiling, anchors, archive = replay(args, dest)
    timing = {}
    books, sizes = responses(rows, labels, choices, ceiling, archive, timing)
    fit_records(rows, labels, choices, sizes, timing)
    scores = {k: evaluate(ids, labels[st.TRAIN:]) for k, ids in choices.items()}
    results = screen(scores, sizes, ceiling)
    with file.open("xb") as f:
        np.savez_compressed(f, **choices)
    with np.load(file) as saved:
        for name in choices:
            np.testing.assert_array_equal(saved[name], choices[name])
    result = dict(job=job, protocol=PROTOCOL, archive=ARCHIVE, source=archive["source"],
                  code=q.sha(Path(__file__)), choices=q.sha(file), choice_file=file.name, seeds=st.SEEDS,
                  paired_families=16, bootstrap_seed=12012, draws=20000, model_calls=1, output_bytes=640,
                  anchors=anchors, codebooks=books, timing=timing, **results)
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(results["budgets"], indent=2))


if __name__ == "__main__":
    main()
