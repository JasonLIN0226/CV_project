"""Pair exact and sampled policy gradients for the same frozen PushT world model."""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.aggregate_results import acquisition_learned as R
from scripts.aggregate_results.acquisition_crossover_local import guard, read
from scripts.aggregate_results.acquisition_learned_mac import METRICS, initialization, verify_scores

A, X = R.A, R.X
ROOT = Path(__file__).resolve().parents[2]
PANEL = "acquisition_learned_20261213"
STARTS = {"cold": "Random", "terminal": "Final supervision"}
PAIRS = {start: (start+"_mixed_DP", start+"_mixed_sampled") for start in STARTS}


def verify_code(signature, driver):
    required = {str(Path(m.__file__).resolve().relative_to(ROOT)) for m in
                (R.L, X, X.W, A, X.B, X.F, X.F.R)}
    required.add(f"scripts/train_scorer/{driver}.py")
    hashes = signature["code"]
    if not required.issubset(hashes):
        raise ValueError("Missing training sources")
    for name, checksum in hashes.items():
        path = (ROOT / name).resolve()
        if path.suffix != ".py" or not path.is_relative_to(ROOT) or A.sha(path) != checksum:
            raise ValueError("Changed training source")


def inputs(args, version):
    root = args.work / X.T.SOURCE / version
    groups = read(root / "groups.json")
    if len(groups) != 96 or not all(g.startswith("cog_validation_") for g in groups):
        raise ValueError("Expected 96 development episodes")
    ids = np.stack([np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3):
        raise ValueError("Expected 32 families with three siblings")
    basis, clocks = A.sha(root / "bases.pt"), {}
    for split, count in (("train", 2880), ("validation", 96)):
        name = f"{split}_clocks"
        stamp = read(args.out.parent / R.L.CROSS / version / f"{name}.json")
        if ((stamp["version"], stamp["split"], stamp["count"]) != (version, split, count)
                or stamp["input_sha256"] != A.sha(root / f"{split}.pt") or stamp["basis_sha256"] != basis
                or stamp["sha256"] != A.sha(args.work / R.L.CROSS / version / f"{name}.pt")):
            raise ValueError("Changed input split, basis or query targets")
        clocks[split] = stamp
    q = A.load(root / "validation.pt", "cpu")["q"].numpy()
    if q.shape != (96,) or int((q - X.F.FIRST + 1).sum()) != clocks["validation"]["queries"]:
        raise ValueError("Changed query count")
    return groups, ids, q, clocks


def load(args, version, seed, groups, q, clocks):
    ref = SimpleNamespace(work=args.work, out=args.out.parent / PANEL, scope="targets")
    rows, logs, meta = R.load(ref, version, seed, groups, q)
    old, exact = meta["archive"], meta["targets"]
    base, target = old["signature"], exact["signature"]
    prior = args.out.parent / R.L.CROSS / version / f"crossover_{seed}.json"
    targets = ref.out / version / f"targets_{seed}.json"
    source = args.out / version / f"sampled_{seed}.json"
    pack = read(source)
    fit = pack["fit"]
    sig = fit["signature"]
    actor = A.SEEDS[seed]
    keys = ("version", "seed", "selector", "device", "torch", "crossover", "world", "train", "basis")
    if (any(sig[k] != target[k] for k in keys) or sig["arm"] != "sampled"
            or (version, seed, actor) != (sig["version"], sig["seed"], sig["selector"])
            or sig["protocol"] != A.sha(args.out / "protocol.md") or base["train"] != clocks["train"]
            or pack["development"] != clocks["validation"] or pack["families"] != groups):
        raise ValueError("Changed model, seed pair, environment, protocol or family order")
    verify_code(sig, "acquisition_sampled")
    verify_code(target, "acquisition_learned_targets")
    for name, study, files in (("origin", X.T.SOURCE, ("reader.pt", "selector.pt", "terminal.pt")),
                               ("frozen", X.W.TRANSFER + "_retry1", ("selector.pt", "terminal.pt"))):
        folder = args.work / study / version / f"reader_{seed}"
        if base[name] != {file: A.sha(folder / file) for file in files}:
            raise ValueError("Changed frozen world model")
    folder = args.work / args.out.name / version / f"reader_{seed}" / "sampled"
    sampled = {pair[1] for pair in PAIRS.values()}
    if set(fit["arms"]) != sampled or set(pack["scores"]) != sampled:
        raise ValueError("Incomplete sampled panel")
    for split, tables in (
            ("train", (old["training_tables"], exact["observed"], fit["observed"])),
            ("validation", tuple(read(p)["validation_tables"] for p in (prior, targets, source)))):
        if any(t["queries"] != clocks[split]["queries"] or t["pairs"] != tables[0]["pairs"]
               or t["pairs"] <= 0 or not 0 < t["seconds"] < np.inf for t in tables):
            raise ValueError("Unmatched prediction tables")
    initial, count, order = initialization(actor)
    if not fit["order_sha256"] == exact["order_sha256"] == order:
        raise ValueError("Unexpected training order")
    if not 0 <= fit["gradient_max_difference"] <= 1e-12:
        raise ValueError("Failed integrated gradient check")
    mac = logs[R.FOCUS]["actual_mac"]
    for start, (dp, other) in PAIRS.items():
        expected = initial if start == "cold" else logs["terminal_B0"]["sha256"]
        info = fit["arms"][other]
        if (info["paths"] != 16 or info["parameters"] != count or logs[R.COLD]["parameters"] != count
                or info["uniform_seed"] != actor + 51000 or info["sampled_paths"] != 1350 * 64 * 16
                or not 0 <= info["capture_max_error"] < np.inf):
            raise ValueError("Unexpected estimator or selector capacity")
        for entry in (info, logs[dp]):
            history = np.asarray(entry["mse"])
            if (entry["initial_sha256"] != expected or entry["updates"] != 1350
                    or not 0 < entry["actual_mac"] == mac or not 0 < entry["seconds"] < np.inf
                    or history.shape != (30,) or not np.isfinite(history).all() or (history < 0).any()):
                raise ValueError("Changed initialization or training budget")
        if info["sha256"] != A.sha(folder / f"{other}.pt"):
            raise ValueError("Changed sampled checkpoint")
    if read(folder / "fit.json") != fit:
        raise ValueError("Changed sampled fit receipt")
    scores = {dp: rows[dp] for dp, _ in PAIRS.values()}
    scores.update(pack["scores"])
    verify_scores(scores, q)
    record = dict(seed=seed, selector=actor, sampled=fit, exact={k: logs[k] for k in (R.COLD, R.FOCUS)},
                  supervised=logs["terminal_B0"], order_sha256=order,
                  receipts={path.name: A.sha(path) for path in (prior, targets, source)},
                  seconds_tables=dict(cold=exact["observed"]["seconds"], terminal=old["training_tables"]["seconds"],
                                      sampled=fit["observed"]["seconds"]))
    return scores, record


def compare(packs, ids, draws):
    results = {}
    for start, (dp, sampled) in PAIRS.items():
        results[start] = {}
        for metric in METRICS:
            exact, estimate = [np.array([scores[arm][metric] for scores, _ in packs])[:, ids].mean(2)
                               for arm in (dp, sampled)]
            contrast = R.H.paired(exact - estimate, draws)
            results[start][metric] = dict(exact=exact.mean(), sampled=estimate.mean(), contrast=contrast,
                                          exact_by_seed=exact.mean(1).tolist(), sampled_by_seed=estimate.mean(1).tolist())
    return dict(results=results, fits=[record for _, record in packs])


def aggregate(args):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    seeds = list(A.SEEDS)[:args.seeds]
    data, first = {}, None
    for version in ("v5c", "v5b"):
        groups, ids, q, clocks = inputs(args, version)
        if first is not None and groups != first:
            raise ValueError("Unpaired rendering families")
        first = groups
        packs = [load(args, version, seed, groups, q, clocks) for seed in seeds]
        data[version] = compare(packs, ids, draws)
    complete = args.seeds == 3
    decision = None
    if complete:
        primary = data["v5c"]["results"]["cold"]["mixed"]["contrast"]
        decision = "favors exact DP" if primary["hi"] < 0 else (
            "favors sampled gradients" if primary["lo"] > 0 else "is inconclusive")
    return dict(data=data, primary=decision, complete=complete, families=first,
                seed_pairs=[(s, A.SEEDS[s]) for s in seeds], bootstrap=65433,
                draws=len(draws), job=os.environ.get("SLURM_JOB_ID"))


def render(result, filename):
    title = "Complete" if result["complete"] else "Interim"
    pairs = result["seed_pairs"]
    lines = [f"# {title} PushT comparison of exact and sampled policy gradients", "",
             f"[Protocol](protocol.md) · [Seed estimates and fit receipts]({filename})", "",
             f"{len(pairs)} of 3 seed pairs. The primary outcome is greedy mixed forecast MSE on distractors "
             "from a random start. Negative differences favor exact DP. Other comparisons are secondary.", ""]
    if result["primary"]:
        delta = result["data"]["v5c"]["results"]["cold"]["mixed"]["contrast"]
        lines += [f"The primary comparison {result['primary']} at {R.H.uncertainty(delta)}.", ""]
    lines += ["Both methods train on the observed future using the same frozen A6 world model and evaluate the "
              "last checkpoint. Mixed MSE averages the final query and mean earlier query equally. Each query "
              "averages standardized feature MSE at +6 and +12. Stochastic final MSE integrates the fitted "
              "policy at temperature one. This study measures forecasting on logged trajectories.", "",
              "Paired 95% percentile intervals resample 32 development families using 20,000 common draws "
              "with seed 65433. Each family averages its three siblings and all fitted seed pairs. "
              "Intervals condition on the fits and are unadjusted across comparisons.", ""]
    for version, panel in result["data"].items():
        lines += ["## " + R.NAMES[version], "",
                  "| Start | Forecast MSE | Exact | Sampled | Exact − sampled [95%] |", "|---|---|---:|---:|---:|"]
        for start, label in STARTS.items():
            for metric, name in METRICS.items():
                row = panel["results"][start][metric]
                lines.append(f"| {label} | {name} | {row['exact']:.6f} | {row['sampled']:.6f} | "
                             f"{R.H.uncertainty(row['contrast'])} |")
        lines += ["", "### Greedy mixed MSE and selector training time", "",
                  "| World model | Selector | Start | Exact | Sampled | Difference | Seconds exact / sampled |",
                  "|---:|---:|---|---:|---:|---:|---:|"]
        for i, record in enumerate(panel["fits"]):
            for start, (dp, sampled) in PAIRS.items():
                row = panel["results"][start]["mixed"]
                exact_time = record["exact"][dp]["seconds"]
                sampled_time = record["sampled"]["arms"][sampled]["seconds"]
                lines.append(f"| {record['seed']} | {record['selector']} | {STARTS[start]} | "
                             f"{row['exact_by_seed'][i]:.6f} | {row['sampled_by_seed'][i]:.6f} | "
                             f"{row['contrast']['seed_diff'][i]:+.6f} | {exact_time:.1f} / {sampled_time:.1f} |")
        table = panel["fits"][0]["sampled"]["observed"]
        times = [np.mean([fit["seconds_tables"][k] for fit in panel["fits"]]) for k in ("cold", "terminal", "sampled")]
        warm = np.mean([fit["supervised"]["seconds"] for fit in panel["fits"]])
        lines += ["", f"Each training table contains {table['pairs']:,} pair forecasts across {table['queries']:,} "
                  f"queries. Average preparation took {times[0]:.1f} s for random-start DP, {times[1]:.1f} s for "
                  f"supervised-start DP and {times[2]:.1f} s for the shared sampled table. "
                  f"The shared supervised start added {warm:.1f} s on average.", ""]
    mac = result["data"]["v5c"]["fits"][0]["exact"][R.COLD]["actual_mac"]
    lines += ["## Matched training and deployment", "",
              f"Both methods use 1,350 updates and {mac:,} selector linear multiply-accumulates per fit on H200. "
              "They compute the same exhaustive selector logits. The sampled estimator follows 16 independent "
              "paths per training history and uses the other paths’ mean remaining cost as a baseline. "
              "This matches network work while sampling and backward operations can differ. Both policies keep "
              "two historical slots (1,056 bytes with metadata) plus four recent frames and use zero world-model "
              "calls per eviction. No new simulator interactions were required.", ""]
    return "\n".join(lines)


def report(args):
    suffix = "" if args.seeds == 3 else f"_interim_{args.seeds}"
    summary, md = args.out / f"summary{suffix}.json", args.out / f"results{suffix}.md"
    if summary.exists() or md.exists():
        raise FileExistsError("Preserving existing report")
    result = aggregate(args)
    text = render(result, summary.name)
    X.write_json(summary, result)
    md.write_text(text)
    print(md, result["primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=3)
    sys.addaudithook(guard)
    report(parser.parse_args())
