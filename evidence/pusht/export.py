"""Optional export from a directory of archived PushT run receipts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SEEDS = (17, 29, 43)
ARMS = ("dp_terminal", "dp_dense")
METRICS = ("early", "final", "mixed", "all_clocks", "marker_hit", "identify", "h6", "h12")
FIXED = ("first_frame", "random_pair", "pair_oracle")
FAMILIES = [f"cog_validation_{i:03d}" for i in range(32) for _ in range(3)]
IDS = [f"{family}_s{i % 3}" for i, family in enumerate(FAMILIES)]


def read(path):
    return json.loads(path.read_text())


def ordered(row, keys):
    if sorted(row["id"]) != IDS:
        raise ValueError("Unmatched PushT episode IDs")
    return np.column_stack([row[key] for key in keys])[np.argsort(row["id"])]


def build(runs, variant, evidence):
    def save(key, values):
        evidence.setdefault(f"{variant}_{key}", []).append(values)

    exact = runs / "pusht_exact_dp_all_clocks"
    start = runs / "acquisition_mixed_start_20261213"
    baseline = runs / "pusht_baselines_20261204"
    target = runs / "matched_targets_20261210"
    marks = read(target / "pusht" / variant / "validation_marker_frames.json")
    cue = np.array([marks[i] for i in IDS])
    evidence[variant + "_cue"] = cue.astype(np.int16)
    prior, = (runs / "pusht_cog_20261124").glob(f"*-{variant}-*t960*predictor.json")
    fixed = read(prior)["per_seed"]
    for seed, selector in zip(SEEDS, [113, 127, 149]):
        sub = Path(variant) / f"seed_{seed}"
        d = read(exact / sub / "dp.json")
        np.testing.assert_equal([d["seed"], d["version"], d["horizons"]], [seed, variant, [6, 12]])
        if d["ids"] != IDS or d["family"] != FAMILIES:
            raise ValueError("Unexpected exact-DP cohort")
        save("query", np.array(d["clocks"], np.int16))
        for arm in ARMS:
            row = d["methods"][arm]
            for i, clock in enumerate(row["per_clock"]):
                if len(clock) != d["clocks"][i] - 5:
                    raise ValueError("Incomplete PushT clocks")
                np.testing.assert_allclose(clock[-1], row["final"][i], atol=1e-7)
                np.testing.assert_allclose(np.mean(clock[:-1], 0), row["early"][i], atol=1e-7)
            kept = np.array(row["kept"], np.int16)
            hits = (kept[:, :, None] == cue[:, None, :]).any(-1).sum(1)
            np.testing.assert_array_equal(hits, row["markers_kept"])
            save(arm + "_kept", kept)
            save(arm + "_correct", np.array(row["sibling_correct"], bool))
            for k in ("early", "final"):
                save(arm + "_" + k, row[k])

        a = read(runs / "acquisition_crossover_20261212" / variant / f"crossover_{seed}.json")
        b = read(start / variant / f"sampled_{seed}.json")
        if a["development"] != b["development"] or a["families"] != FAMILIES or b["families"] != FAMILIES:
            raise ValueError("Mixed-start inputs differ")
        for name, mode, packet in [("mixed_mixed_DP", "exact", a), ("mixed_mixed_sampled", "sampled", b)]:
            signature = packet["fit"]["signature"]
            if signature["selector"] != selector or signature["seed"] != seed or signature.get("version", signature.get("variant")) != variant:
                raise ValueError("Mixed-start seed mismatch")
            row = packet["scores"][name]
            save(mode + "_kept", np.array(row["kept"], np.int16))
            scores = np.array([row[k] for k in ("early", "terminal", "stochastic")], np.float32)
            np.testing.assert_array_equal(scores[:2].mean(0), row["mixed"])
            save(mode + "_loss", scores)

        src = baseline / sub
        ctrl = read(src / "controls.json")
        panel = dict(ctrl["episodes_by_method"])
        for path in sorted(src.glob("*.json")):
            if path.stem != "controls":
                record = read(path)
                if record["predictor_sha256"] != ctrl["predictor_sha256"]:
                    raise ValueError("Baseline checkpoint mismatch")
                panel[path.stem] = record["episodes"]
        for label, row in panel.items():
            save("panel_" + label, ordered(row, ["h6_mse", "h12_mse"]))
        for label in FIXED:
            save("aggregate_" + label, [fixed[str(seed)][label][h]["mse"] for h in ("h6", "h12")])
        replay = read(target / "pusht" / sub / "controls.json")
        imitation = read(target / "pusht" / sub / "episodes.json")
        if len({z["predictor_sha256"] for z in (d, ctrl, replay, imitation)}) != 1:
            raise ValueError("Frozen world model mismatch")
        for tag, row in [("real", replay["episodes_by_method"]["deletion_cost"]),
                         ("imitation", imitation["deletion_cost"]),
                         ("full_history", imitation["full_history"])]:
            save("matched_" + tag, ordered(row, ["h6_mse", "h12_mse"]))
            if tag != "full_history":
                save("matched_" + tag + "_kept", ordered(row, ["kept"]).astype(np.int16))

    d = read(exact / "summary.json")[variant]
    feedback = {a: {k: d["means"][a][k] for k in METRICS} for a in ARMS}
    deltas = d["differences"]["dp_dense minus dp_terminal"]
    feedback["paired"] = {k: [deltas[k]["delta"], *deltas[k]["interval"]] for k in METRICS}
    m = read(start / "summary.json")["by_rendering"][variant]
    comparison = {k: {arm: row[arm] for arm in ("exact", "sampled")} for k, row in m["matched"].items()}
    comparison["paired"] = {k: [row["contrast"][n] for n in ("diff", "lo", "hi")]
                            for k, row in m["matched"].items()}
    comparison["different_pairs"] = sum(x["differing_pairs"] for x in m["fits"])
    t = read(target / "pusht_summary.json")[variant]
    matched = {k: v["horizons"] for k, v in t["methods"].items()}
    matched["same_pair"] = t["same_pair_a_b"]
    matched["paired"] = {k: [v["difference"], *v["ci95"]] for k, v in t["paired"].items()}
    panel = read(baseline / "summary.json")
    scores = {k: [v[h]["mse"] for h in ("h6", "h12")] for k, v in panel["versions"][variant].items()}
    result = dict(feedback=feedback, mixed_start=comparison, matched=matched, baselines=scores)
    if variant == "v5c":
        c = panel["v5c_best_online_vs_ours"]
        if c["baseline"] != "pafu_kv_aux":
            raise ValueError("Changed online competitor")
        result["pafu_minus_deletion_h12"] = [c["mse_difference"], *c["percentile_ci95"]]
    return result


def export(runs, dest):
    evidence = {"family": np.repeat(np.arange(32, dtype=np.int16), 3)}
    expected = {v: build(runs, v, evidence) for v in ("v5b", "v5c")}
    path = dest / "episodes.npz"
    np.savez_compressed(path, **dict(sorted(evidence.items())))
    data = dict(expected=expected, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest / "reference.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).resolve().parent)
