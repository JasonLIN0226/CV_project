"""Audit and pair cold mixed target swaps trained on Apple MPS and scored on CPU."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.acquisition_crossover_local import guard, read
from scripts.aggregate_results.acquisition_learned import compare, H, NAMES
from scripts.train_scorer import acquisition_learned_mac as T

A, X, S = T.A, T.X, T.S
OBS, IMIT = T.ARMS
ORDER = [29, 43, 17]
METRICS = {"mixed": "Greedy mixed", "early": "Greedy earlier", "terminal": "Greedy final",
           "stochastic": "Stochastic final"}


def sources():
    paths = (T.__file__, T.H.__file__, *T.H.sources(), T.M.__file__, T.L.__file__,
             T.L.T.__file__, S.__file__, A.DP.__file__, X.P.__file__)
    return {str(Path(p).resolve().relative_to(S.ROOT)): A.sha(Path(p)) for p in paths}


def initialization(actor):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(actor)
        net = T.F.R.Scorer()
    orders = torch.stack([torch.randperm(2880, generator=torch.Generator().manual_seed(actor + 1000*e))
                          for e in range(30)])
    return T.weights(net), A.count(net), X.digest(orders)


def verify_scores(scores, q):
    for score in scores.values():
        kept = np.asarray(score["kept"])
        if (kept.shape != (96, 2) or kept.dtype.kind not in "iu"
                or not ((0 <= kept[:, 0]) & (kept[:, 0] < kept[:, 1]) & (kept[:, 1] <= q - A.R)).all()):
            raise ValueError("Invalid deployed memory")
        for metric in METRICS:
            a = np.asarray(score[metric])
            if a.shape != (96,) or not np.isfinite(a).all() or (a < 0).any():
                raise ValueError("Invalid episode MSE")
        if not np.allclose(score["mixed"], np.mean([score["terminal"], score["early"]], axis=0),
                           rtol=1e-6, atol=1e-6):
            raise ValueError("Incorrect mixed feedback weights")


def load(version, seed, groups, q, clocks):
    path = T.OUT / version / f"targets_{seed}.json"
    folder = T.CACHE / version / f"reader_{seed}"
    reference = T.OUT.parent / S.BASE / version / f"crossover_{seed}.json"
    old, pack = read(reference), read(path)
    fit = pack["fit"]
    sig, ref = fit["signature"], old["fit"]["signature"]
    actor = A.SEEDS[seed]
    if (sig["gpu"] != "mps" or sig["torch"] != str(torch.__version__)
            or sig["code"] != sources() or sig["protocol"] != A.sha(T.OUT / "protocol.md")):
        raise ValueError("Different training hardware, software or protocol")
    if ((version, seed, actor) != (sig["variant"], sig["seed"], sig["selector"])
            or any(sig[k] != ref[k] for k in ("variant", "seed", "selector", "train", "origin", "frozen"))
            or sig["train"] != clocks["train"] or old["development"] != clocks["validation"]
            or pack["development"] != old["development"]
            or pack["families"] != groups or old["families"] != groups):
        raise ValueError("Different frozen model, seeds, splits or family order")
    for key, source, names in (("origin", X.T.SOURCE, ("reader.pt", "selector.pt", "terminal.pt")),
                               ("frozen", X.W.TRANSFER + "_retry1", ("selector.pt", "terminal.pt"))):
        directory = S.DATA / source / version / f"reader_{seed}"
        if sig[key] != {name: A.sha(directory / name) for name in names}:
            raise ValueError("Changed frozen world model")
    obs, imitation = fit["observed"], fit["imitation"]
    for table, prior, split in ((obs, old["fit"]["training_tables"], "train"),
                                (pack["validation_tables"], old["validation_tables"], "validation")):
        if (table["pairs"] != prior["pairs"] or table["pairs"] <= 0
                or table["queries"] != prior["queries"] or table["queries"] != clocks[split]["queries"]):
            raise ValueError("Unmatched prediction tables")
    if (imitation["pairs"] != obs["pairs"] or imitation["full_reference_calls"] != obs["queries"]
            or imitation["pair_checks"] != obs["queries"] or imitation["extra_pair_checks"] <= 0
            or not math.isfinite(imitation["worst_decoded"])):
        raise ValueError("Unmatched imitation queries or missing decoded check")
    if any(set(row) != set(T.ARMS) for row in (fit["arms"], fit["parity"], pack["scores"])):
        raise ValueError("Require exactly the two matched cold arms")
    initial, parameters, order = initialization(actor)
    if order != fit["order_sha256"]:
        raise ValueError("Mismatched minibatch order")
    for arm, entry in fit["arms"].items():
        check = fit["parity"][arm]
        if check["rows"] != [0, 1439, 2879] or any(
                not math.isfinite(check[k]) or check[k] < 0 for k in ("loss", "gradient")):
            raise ValueError("Invalid CPU versus MPS parity check")
        history = np.asarray(entry["mse"])
        if (entry["initial_sha256"] != initial or entry["parameters"] != parameters or entry["updates"] != 1350
                or history.shape != (30,) or not np.isfinite(history).all() or (history < 0).any()
                or not math.isfinite(entry["seconds"]) or entry["seconds"] <= 0):
            raise ValueError("Changed initialization, capacity or training schedule")
        if (entry["sha256"] != A.sha(folder / f"{arm}.pt")
                or read(folder / f"{arm}.json") != dict(signature=sig, entry=entry)):
            raise ValueError("Changed checkpoint or fit receipt")
    verify_scores(pack["scores"], q)
    return pack["scores"], fit["arms"], dict(fit=fit, targets_sha256=A.sha(path), crossover_sha256=A.sha(reference))


def aggregate(version, seeds):
    if not seeds or list(seeds) != ORDER[:len(seeds)]:
        raise ValueError("Use a complete prefix of seed order 29 43 17")
    base = S.DATA / X.T.SOURCE / version
    groups = read(base / "groups.json")
    if len(groups) != 96 or not all(g.startswith("cog_validation_") for g in groups):
        raise ValueError("Expected development families only")
    ids = np.stack([np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3):
        raise ValueError("Require 32 families with three siblings")
    clocks = {}
    basis = A.sha(base / "bases.pt")
    for split, count in (("train", 2880), ("validation", 96)):
        name = f"{split}_clocks"
        stamp = read(T.OUT.parent / S.BASE / version / f"{name}.json")
        if ((stamp["version"], stamp["split"], stamp["count"]) != (version, split, count)
                or stamp["input_sha256"] != A.sha(base / f"{split}.pt") or stamp["basis_sha256"] != basis
                or stamp["sha256"] != A.sha(S.DATA / S.BASE / version / f"{name}.pt")):
            raise ValueError("Changed inputs, basis or clock targets")
        clocks[split] = stamp
    q = A.load(base / "validation.pt", "cpu")["q"].numpy()
    if q.shape != (96,):
        raise ValueError("Invalid development queries")
    packs = [load(version, seed, groups, q, clocks) for seed in seeds]
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    panel = compare(packs, ids, draws)
    delta = panel["contrasts"]["mixed"][OBS][IMIT]
    complete = list(seeds) == ORDER
    decision = None
    if complete and version == "v5c":
        decision = ("favors observed futures" if delta["hi"] < 0 else
                    "favors imitation" if delta["lo"] > 0 else "is inconclusive")
    return dict(version=version, device="mps", evaluation="cpu", complete=complete, primary=decision,
                seed_pairs=[(s, A.SEEDS[s]) for s in seeds], bootstrap=65433, draws=len(draws),
                families=groups, development=clocks["validation"], data=panel)


def render(report, filename):
    panel, version = report["data"], report["version"]
    pairs = report["seed_pairs"]
    title = "Complete" if report["complete"] else "Interim"
    lines = [f"# {title} MPS target comparison · {NAMES[version]}", "",
             f"[Protocol](protocol.md) · [Paired effects and fit receipts]({filename})", "",
             f"{len(pairs)} of 3 seed pairs. Both selectors started from the same random weights and trained for "
             "1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed "
             "futures for both arms. No other training hardware enters the estimates.", "",
             "Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query "
             "and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors "
             "is primary. Clean, component and stochastic results are secondary.", ""]
    if report["primary"]:
        lines.extend([f"The primary target comparison {report['primary']}.", ""])
    lines.extend(["| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |", "|---|---:|---:|---:|"])
    for key, label in METRICS.items():
        m = panel["means"][key]
        delta = H.uncertainty(panel["contrasts"][key][OBS][IMIT])
        lines.append(f"| {label} | {m[OBS]:.6f} | {m[IMIT]:.6f} | {delta} |")
    lines.extend(["", "## Seed pairs", "",
                  "| World model | Selector | Forecast MSE | Observed | Imitation | Difference |",
                  "|---:|---:|---|---:|---:|---:|"])
    for i, (seed, actor) in enumerate(pairs):
        for key, label in METRICS.items():
            x, y = (panel["per_seed"][key][arm][i] for arm in T.ARMS)
            lines.append(f"| {seed} | {actor} | {label} | {x:.6f} | {y:.6f} | {x-y:+.6f} |")
    lines.extend(["", "Paired 95% percentile intervals resample 32 reused development families 20,000 times "
                  "with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals "
                  "condition on these fits and are unadjusted. This study measures forecasts only.", ""])
    return "\n".join(lines)


def report(version, seeds):
    suffix = f"{version}_{len(seeds)}"
    summary, md = T.OUT / f"summary_{suffix}.json", T.OUT / f"results_{suffix}.md"
    if summary.exists() or md.exists():
        raise FileExistsError(f"Preserving existing report {suffix}")
    result = aggregate(version, seeds)
    text = render(result, summary.name)
    X.write_json(summary, result)
    md.write_text(text)
    print(md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=ORDER, choices=ORDER)
    args = parser.parse_args()
    sys.addaudithook(guard)
    report(args.version, args.seeds)
