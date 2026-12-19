"""E4 one-station information access with the original physical decision times."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_budget as b

q, st, e4 = b.q, b.st, b.e4
PROTOCOL = "0276b5f4fca593e380aeabe3eea2ebad3831936c371cf8f35f3ab780b71596ae"
PRIOR = "28fcf09c6917dc2a9eeb4aed35e183f5b8d7794c6c553b9998ebc733ee44af58"
GAPS = (0, 5, 10, 20, 40, 80)
ARMS = tuple(f"gap_{d}" for d in GAPS) + ("first_pose",)


def freeze(row):
    """Save separate trials at their stopping clocks during one common causal pass."""
    p, a = row["observed"], row["commands"]
    end = len(a)-4
    if (end <= max(GAPS) or p.shape != (len(a)+1, 3) or a.shape != (len(a), 2)
            or not np.isfinite(p).all() or not np.isfinite(a).all()):
        raise ValueError("Incomplete trajectory or insufficient history for the 80-command gap")
    stops = {end-d: f"gap_{d}" for d in GAPS}
    stops[0] = "first_pose"
    deltas = e4.increments(row)
    if deltas.shape != (end+1, 16):
        raise ValueError("Historical transition count changed")
    h = np.zeros(16, dtype=np.float16)
    output = {}
    for t, delta in enumerate(deltas):
        h = (h.astype(float)+delta).astype(np.float16)
        if h.nbytes != 32 or not np.isfinite(h).all():
            raise ValueError("Invalid historical register")
        if t in stops:
            output[stops[t]] = h.copy()
    if set(output) != set(ARMS) or output["first_pose"][3:].any():
        raise ValueError("Unexpected activation schedule")
    return output


def context(row, state):
    if state.dtype != np.float16 or state.shape != (16,):
        raise ValueError("Expected a 32-byte historical register")
    recent = {k: row[k][-4:] for k in ("observed", "commands")}
    return e4.features(recent, state.astype(float))


def estimate(x):
    if x.shape != (192, 5, 3) or not np.isfinite(x).all():
        raise ValueError("Expected six siblings, five goals, three seeds per family")
    grouped = x.reshape(32, 6, 5, 3)
    return dict(interval=q.bootstrap(grouped), by_seed=grouped.mean((0, 1, 2)).tolist(),
                by_family=grouped.mean((1, 2, 3)).tolist())


def replay(args, dest):
    b.checked(dest/"protocol.md", PROTOCOL)
    old = dest.parent/"physical_budget_20261213"
    prior = b.checked(old/"budget_26503455.json", PRIOR)
    b.checked(Path(b.__file__), prior["code"])
    rows, labels, choices, ceiling, anchors, archive = b.replay(args, old)
    if prior["anchors"] != anchors or prior["archive"] != b.ARCHIVE or prior["source"] != archive["source"]:
        raise ValueError("Changed physical table")
    file = args.work/prior["choice_file"]
    b.checked(file, prior["choices"])
    with np.load(file, allow_pickle=False) as saved:
        for k in ("recent", "full", "half16"):
            np.testing.assert_array_equal(choices[k], saved[k])
    choices["gap_0"] = choices.pop("half16")
    scores = {k: b.evaluate(ids, labels[st.TRAIN:]) for k, ids in choices.items()}
    ref = archive["results"]["1"]
    half = ref["late_target"]["half16"]
    if ref["families"] != 32 or half["peak_bytes"] != 32 or half["outcomes_model_calls"] != 1:
        raise ValueError("Changed one-station replay")
    checks = ((estimate(scores["gap_0"])["interval"], half["success"]),
              (estimate(scores["gap_0"])["by_seed"], half["by_seed"]),
              (estimate(ceiling[..., None]-scores["gap_0"])["interval"], half["ceiling_minus_control"]),
              (estimate(scores["full"]-scores["recent"])["interval"], ref["full_minus_recent"]),
              (q.bootstrap(ceiling.reshape(32, 6, 5)), ref["factual_ceiling"]))
    for new, old_value in checks:
        np.testing.assert_allclose(new, old_value, rtol=0., atol=1.e-12)
    return rows, labels, choices, ceiling, archive


def fit(rows, labels, choices):
    start = time.perf_counter()
    trials = [freeze(r) for r in rows]
    for row, states in zip(rows, trials):
        np.testing.assert_array_equal(states["gap_0"], st.streamed(row["observed"], row["commands"], True))
        np.testing.assert_allclose(context(row, states["gap_0"]), st.inputs(row, "half"), rtol=0, atol=1.e-10)
    timing = dict(common_pass_and_checks_seconds=time.perf_counter()-start)
    for key in ARMS:
        start = time.perf_counter()
        x = np.stack([context(r, s[key]) for r, s in zip(rows, trials)])
        elapsed = time.perf_counter()-start
        if x.shape != (960, 40) or not np.isfinite(x).all():
            raise ValueError("Unexpected predictor inputs")
        ids, costs = e4.train(x, labels)
        if key == "gap_0":
            np.testing.assert_array_equal(ids, choices[key])
        if any(s["output_bytes_per_station"] != 640 for s in costs):
            raise ValueError("Unexpected predictor output")
        choices[key] = ids
        timing[key] = dict(feature_seconds=elapsed, fits=costs)
        print(key, "verified" if key == "gap_0" else "fitted", flush=True)
    return timing


def report(choices, labels, ceiling):
    if set(choices) != {"recent", "full", *ARMS} or not np.array_equal(ceiling, labels.max(1)):
        raise ValueError("Missing schedule or changed factual upper bound")
    y = {k: b.evaluate(ids, labels) for k, ids in choices.items()}
    best = np.broadcast_to(ceiling[..., None], (192, 5, 3))
    arms = {}
    for k in ARMS:
        different = (choices[k] != choices["gap_0"]).transpose(1, 2, 0)
        arms[k] = dict(success=estimate(y[k]), minus_recent=estimate(y[k]-y["recent"]),
                       minus_zero_gap=estimate(y[k]-y["gap_0"]),
                       disagreement_vs_zero_gap=estimate(different), ceiling_minus_arm=estimate(best-y[k]))
    return dict(arms=arms, primary_80_minus_0=arms["gap_80"]["minus_zero_gap"],
                gap_80_minus_first_pose=estimate(y["gap_80"]-y["first_pose"]),
                recent=estimate(y["recent"]), full=estimate(y["full"]), ceiling=estimate(best))


def clocks(rows):
    query = np.array([len(r["commands"]) for r in rows], dtype=np.int64)
    if query.shape != (960,) or query.min() <= max(GAPS)+4:
        raise ValueError("Missing suitable stopping clocks")
    times = {"query": query, "first_pose": np.zeros_like(query)}
    times.update({f"gap_{d}": query-4-d for d in GAPS})
    def span(x):
        return [int(x.min()), int(x.max())]
    return times, {k: dict(train=span(x[:st.TRAIN]), development=span(x[st.TRAIN:])) for k, x in times.items()}


def main():
    args = q.arguments()
    if args.smoke or args.workers != 1 or not __debug__:
        raise ValueError("Use the complete single-worker development replay")
    job = os.environ["SLURM_JOB_ID"]
    dest = args.base/"runs"/"physical_age_20261213"
    output = dest/f"age_{job}.json"
    file = args.work/f"age_choices_{job}.npz"
    if output.exists() or file.exists():
        raise FileExistsError("Preserve earlier studies")
    rows, labels, choices, ceiling, archive = replay(args, dest)
    times, ranges = clocks(rows)
    timing = fit(rows, labels, choices)
    result = report(choices, labels[st.TRAIN:], ceiling)
    arrays = {**choices, **{"clock_"+k: x for k, x in times.items()}}
    with file.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(file, allow_pickle=False) as saved:
        for k, x in arrays.items():
            np.testing.assert_array_equal(x, saved[k])
    result.update(job=job, protocol=PROTOCOL, code=q.sha(Path(__file__)), archive=b.ARCHIVE,
                  prior=PRIOR, source=archive["source"], choices=q.sha(file), choice_file=file.name,
                  query_and_final_write_ranges=ranges, seeds=st.SEEDS, families=32, siblings=6,
                  goals=5, draws=20000, bootstrap_seed=12012, register_bytes=32, first_pose_bytes=6,
                  model_calls=1, output_bytes=640, historical_updates_dropped=GAPS,
                  zero_gap_refit_action_mismatches=0, new_simulator_steps=0, timing=timing)
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result["primary_80_minus_0"]))


if __name__ == "__main__":
    main()
