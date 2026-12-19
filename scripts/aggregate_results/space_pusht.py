"""Compare adapted SPACE to frozen-reader PushT policies on matched development families."""
import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (17, 29, 43)
VARIANTS = {"v5b": "Clean", "v5c": "Distractors"}
ARMS = ("space_paper", "space_code", "space_short", "reservoir")
NAMES = dict(space_paper="SPACE paper", space_code="SPACE code",
             space_short="SPACE short", reservoir="Reservoir")
CONTRASTS = [(b, "space_paper") for b in ("B3", "B1", "B0", "B4")] + [
    ("space_paper", "reservoir"), ("space_code", "space_paper"),
    ("space_short", "space_paper"), ("B3", "space_code"), ("B3", "space_short")]
N_BOOT = 20_000
BOOT_SEED = 20261212


def load(path):
    return json.loads(path.read_text())


def greedy(episodes):
    arr = np.asarray(episodes, dtype=np.float64)
    if arr.shape != (96, 5, 3):
        raise ValueError("Expected 96 development episodes and five evaluation modes")
    return arr[:, -1, :2]


def align(record, panel):
    ids, families = record["ids"], record["family"]
    if len(ids) != 96 or len(set(ids)) != 96 or len(families) != 96:
        raise ValueError("Expected 96 distinct episode IDs and their families")
    if dict(zip(ids, families)) != panel:
        raise ValueError("Episode IDs or family membership changed across arms")
    index = {key: i for i, key in enumerate(ids)}
    return [index[key] for key in panel]


def references(folder, objective, identity, panel):
    warm = load(folder / f"warm_{objective}.json")
    if (not warm["complete"] or warm["objective"] != objective
            or any(warm[k] != value for k, value in identity.items())):
        raise ValueError(f"Warm start mismatch in {folder}")
    rows = {}
    costs = {"teacher_cpu_s": warm["seconds"], "teacher_updates": warm["updates"]}
    for arm in ("B1", "B3", "B4"):
        rec = load(folder / f"{arm}_{objective}.json")
        meta = rec["metadata"]
        if (not rec["complete"] or len(rec["history"]) != 31 or meta["arm"] != arm
                or meta["objective"] != objective or rec["evaluation"][-1] != "greedy"
                or rec["columns"][:2] != ["terminal", "early"]
                or any(rec[k] != value for k, value in identity.items())):
            raise ValueError(f"Invalid reference in {folder} for {arm} {objective}")
        if arm in ("B3", "B4") and meta["teacher"] != warm["sha256"]:
            raise ValueError(f"Inconsistent teacher in {folder}")
        order = align(rec, panel)
        rows[arm] = greedy(rec["final"])[order]
        if arm == "B3":
            rows["B0"] = greedy(rec["history"][0]["episodes"])[order]
        costs[arm] = {k: rec[k] for k in ("gpu", "torch", "cuda", "seconds", "table_calls", "updates")}
    return rows, costs


def estimate(values, draws):
    limits = np.quantile(values[draws].mean(axis=1), (0.025, 0.975))
    return [float(values.mean()), *limits.tolist()]


def summarize(out, variant, readers, draws, reference=None):
    reference = reference or out.parent / "optimization_pusht_20261212"
    panel = None
    seeds = []
    grid = {}
    banks = {}
    for reader in readers:
        for actor in SEEDS:
            subdir = Path(variant) / f"reader_{reader}"
            path = out / subdir / f"actor_{actor}.json"
            rec = load(path)
            identity = dict(variant=variant, reader=reader, actor=actor, reader_sha256=rec["reader_sha256"])
            if any(rec[k] != value for k, value in identity.items()):
                raise ValueError(f"Seed or variant mismatch in {path}")
            bank = banks.setdefault(reader, rec["bank"])
            if any(rec["bank"][k] != bank[k] for k in ("states", "bytes", "train_calls", "train_s", "implementation")):
                raise ValueError(f"Expected shared offline bank preparation across actor seeds in {subdir}")
            if panel is None:
                panel = dict(zip(rec["ids"], rec["family"]))
            order = align(rec, panel)
            rows = {}
            for arm in ARMS:
                arr = np.asarray(rec["arms"][arm], dtype=np.float64)
                if arr.shape != (96, 2):
                    raise ValueError(f"Malformed {arm} output in {path}")
                rows[arm] = arr[order]
            folder = reference / subdir / f"actor_{actor}"
            costs = {}
            for objective in ("terminal", "dense"):
                ref, costs[objective] = references(folder, objective, identity, panel)
                for key, arr in ref.items():
                    rows[f"{key}_{objective}"] = arr
            if any(not np.isfinite(x).all() or np.any(x < 0) for x in rows.values()):
                raise ValueError(f"Invalid MSE in {path} or reference")
            for key, arr in rows.items():
                grid.setdefault(key, []).append(arr)
            seeds.append(dict(**identity, details=rec["details"], reference_costs=costs,
                              means={k: v.mean(axis=0).tolist() for k, v in rows.items()}))
    families = np.asarray(list(panel.values()))
    labels, counts = np.unique(families, return_counts=True)
    if len(labels) != 32 or not np.all(counts == 3):
        raise ValueError("Expected 32 physical families of three siblings")
    indices = np.stack([np.flatnonzero(families == f) for f in labels])
    family = {k: np.mean(v, axis=0)[indices].mean(axis=1) for k, v in grid.items()}
    estimates = {}
    for metric, objective in (("terminal", "terminal"), ("mixed", "dense")):
        values = {}
        for key in (*ARMS, "B0", "B1", "B3", "B4"):
            arr = family[key if key in ARMS else f"{key}_{objective}"]
            values[key] = arr[:, 0] if metric == "terminal" else arr.mean(axis=1)
        estimates[metric] = {k: estimate(v, draws) for k, v in values.items()}
        for a, b in CONTRASTS:
            estimates[metric][f"{a}-{b}"] = estimate(values[a] - values[b], draws)
    return dict(estimates=estimates, seeds=seeds, banks=banks, families=labels.tolist(),
                columns=["terminal", "early"], by_family={k: v.tolist() for k, v in family.items()})


def description(arm):
    return NAMES.get(arm, arm)


def interval(x):
    return f"{x[0]:+.5f} [{x[1]:+.5f}, {x[2]:+.5f}]"


def report(tables, readers, name):
    lines = ["# PushT with a frozen reader and two historical slots", "",
             f"[Full estimates and costs]({name}.json) · [SPACE paper](https://arxiv.org/html/2609.32592v1) · "
             "[Upstream controller](https://github.com/GilliaN-HJ/SPACE)", "",
             "Development only. Each comparison uses the same frozen reader, episodes and +6 and +12 forecasts. "
             "SPACE uses a training-only retrieval bank. At every eviction it sees candidate forecasts conditioned "
             "on a supplied 12-step action plan. The DP selector lacks access to that plan at write time. "
             "The historical reader used cue supervision. No method receives cue labels at deployment.", "",
             "The primary contrasts are B3 minus SPACE paper. B3 starts from the supervised B0 checkpoint. "
             "B1 starts randomly and B4 adds cooling to the warm start. DP uses the final greedy policy trained "
             "for the indicated metric. Mixed MSE gives equal weight to the terminal query and mean earlier error. "
             "SPACE is scored under both metrics with the same decisions.", "",
             "SPACE paper uses reservoir continuation. SPACE code follows the released rollout code's uniform "
             "eviction among the three candidates. Both use 16 warmup decisions. The short variant uses two. "
             "These are adaptations to the PushT reader and MSE. All comparisons beyond the primary contrasts are secondary.", "",
             f"Reader seeds {', '.join(map(str, readers))} and selector seeds 17, 29 and 43. Intervals are marginal "
             "95% percentiles of 20,000 paired resamples of 32 physical families. They condition on fitted seeds "
             "and keep siblings together. Negative differences favor the first method.", "",
             "| B3 minus SPACE paper | Terminal MSE difference | Mixed MSE difference |", "|---|---:|---:|"]
    for v, label in VARIANTS.items():
        est = tables[v]["estimates"]
        cells = [interval(est[m]["B3-space_paper"]) for m in ("terminal", "mixed")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", "| Method | Clean terminal | Distractors terminal | Clean mixed | Distractors mixed |",
                  "|---|---:|---:|---:|---:|"])
    for arm in ("B0", "B1", "B3", "B4", *ARMS):
        cells = [f"{tables[v]['estimates'][m][arm][0]:.5f}" for m in ("terminal", "mixed") for v in VARIANTS]
        lines.append(f"| {description(arm)} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Controller activity and cost", "",
                  "Counts and times sum over evaluated seeds and episodes. SPACE runs on CPU and DP training ran "
                  "on GPU. Timings cover different operations and do not establish a speed comparison. "
                  "The JSON records bank creation and shared DP table costs separately.", "",
                  "| Rendering | Controller | Decisions | Eligible | Overrides | Candidate calls | Seconds |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for v, label in VARIANTS.items():
        for arm in ARMS[:-1]:
            detail = [s["details"][arm] for s in tables[v]["seeds"]]
            totals = [sum(d[key] for d in detail) for key in
                      ("decisions", "eligible", "overrides", "candidate_calls", "runtime_s")]
            cells = [f"{x:,}" for x in totals[:-1]] + [f"{totals[-1]:.2f}"]
            lines.append(f"| {label} | {description(arm)} | " + " | ".join(cells) + " |")
    lines.extend(["", "The bank size includes indexes and basis for one controller. Offline forecast counts and "
                  "time cover both continuations together, once per reader and rendering, shared by three selector seeds.", "",
                  "| Rendering | Reader | Bank states | Bytes per controller bank | Offline calls | Offline seconds |",
                  "|---|---:|---:|---:|---:|---:|"])
    for v, label in VARIANTS.items():
        for reader, bank in tables[v]["banks"].items():
            lines.append(f"| {label} | {reader} | {bank['states']:,} | {bank['bytes']:,} | "
                         f"{bank['train_calls']:,} | {bank['train_s']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--readers", type=int, nargs="+", required=True)
    parser.add_argument("--name", choices=("first", "all"), required=True)
    args = parser.parse_args()
    readers = tuple(args.readers)
    if readers != ((17,) if args.name == "first" else SEEDS):
        parser.error("Use first with reader 17 or all with readers 17 29 43")
    draws = np.random.default_rng(BOOT_SEED).integers(0, 32, size=(N_BOOT, 32))
    tables = {v: summarize(args.out, v, readers, draws, args.reference) for v in VARIANTS}
    if tables["v5b"]["families"] != tables["v5c"]["families"]:
        raise ValueError("Expected shared physical families across renderings")
    result = dict(readers=readers, actors=SEEDS, bootstrap_seed=BOOT_SEED, draws=N_BOOT, variants=tables)
    body = report(tables, readers, args.name)
    destination = args.destination or args.out
    destination.mkdir(parents=True, exist_ok=True)
    if args.reference:
        result["reference"] = args.reference.name
    (destination / f"{args.name}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    (destination / f"{args.name}.md").write_text(body)
    print(body)


if __name__ == "__main__":
    main()
