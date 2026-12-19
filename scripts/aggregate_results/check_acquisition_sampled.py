"""Independently recompute H200 paired results from offline training and deployment receipts."""
import numpy as np

import check_pusht_panels_20261213 as H

ROOT = H.RUNS/"acquisition_sampled_20261213"
STARTS = ("cold", "terminal")


def check_seed(version, seed):
    orig = H.source(version, seed)
    exact = H.read(H.LEARNED/version/f"targets_{seed}.json")
    sample = H.read(ROOT/version/f"sampled_{seed}.json")
    fit, other = sample["fit"], exact["fit"]
    signature = fit["signature"]
    base = orig["fit"]
    H.check(sample["families"] == exact["families"] == orig["families"] == H.FAMILIES, "families")
    H.check(sample["development"] == exact["development"] == orig["development"], "development")
    for k in ("version", "seed", "selector", "device", "torch", "crossover", "world", "train", "basis"):
        H.check(signature[k] == other["signature"][k], k)
    H.check(signature["protocol"] == H.digest(ROOT/"protocol.md") and signature["arm"] == "sampled",
            "protocol")
    for name, digest in signature["code"].items():
        H.check(digest == H.digest(H.RUNS.parent/name), name)
    H.table(fit["observed"], True)
    H.table(sample["validation_tables"])
    H.check(0 <= fit["gradient_max_difference"] <= 1e-12 and
            fit["order_sha256"] == other["order_sha256"], "gradient or order")
    arrays = {}
    for start in STARTS:
        reference = exact if start == "cold" else orig
        control, key = start+"_mixed_DP", start+"_mixed_sampled"
        log, ref = fit["arms"][key], reference["fit"]["arms"][control]
        H.check(log["initial_sha256"] == ref["initial_sha256"] and log["actual_mac"] == ref["actual_mac"] == H.MAC
                and log["updates"] == ref["updates"] == 1350 and log["paths"] == 16
                and log["parameters"] == 329985 and log["sampled_paths"] == 16*30*2880
                and log["uniform_seed"] == H.SEEDS[seed]+51000 and 0 <= log["capture_max_error"] < np.inf,
                "training match")
        if start == "terminal":
            H.check(log["initial_sha256"] == base["arms"]["terminal_B0"]["sha256"], "supervised start")
        pair = [reference["scores"][control], sample["scores"][key]]
        for score in pair:
            H.check_pairs(np.array(score["kept"]), (version, seed, start))
            H.close(score["mixed"], np.array([score["early"], score["terminal"]], np.float32).mean(0), key, 0)
        arrays[start] = pair
    return arrays


def main():
    H.learned("all", 3)
    summary = H.read(ROOT/"summary.json")
    H.check(summary["complete"] and summary["seed_pairs"] == H.GRID[:3] and summary["families"] == H.FAMILIES
            and summary["bootstrap"] == 65433 and summary["draws"] == 20000, "coverage")
    weights = H.bootstrap(65433)
    for version in H.VERSIONS:
        runs = [check_seed(version, seed) for seed in H.SEEDS]
        for start in STARTS:
            changes = [[p["factorized_changes"] for p in run[start]] for run in runs]
            for metric in (*H.GREEDY, "stochastic"):
                row = summary["data"][version]["results"][start][metric]
                exact, sampled = np.array([[p[metric] for p in run[start]] for run in runs]).transpose(1, 0, 2)
                H.check(exact.shape == sampled.shape == (3, 96), "episodes")
                for name, a in zip(("exact", "sampled"), (exact, sampled)):
                    H.close(row[name], a.mean(), name)
                    H.close(row[name+"_by_seed"], a.mean(1), name)
                H.compare(exact, sampled, row["contrast"], weights, metric)
                if metric == "mixed":
                    print(version, start, H.interval(row["contrast"]), "factorized changes", changes)
    main_row = summary["data"]["v5c"]["results"]["cold"]["mixed"]["contrast"]
    expected = ("favors exact DP" if main_row["hi"] < 0 else
                "favors sampled gradients" if main_row["lo"] > 0 else "is inconclusive")
    H.check(summary["primary"] == expected, "primary decision")
    print("Verified exact minus sampled credit", expected)


if __name__ == "__main__":
    main()
