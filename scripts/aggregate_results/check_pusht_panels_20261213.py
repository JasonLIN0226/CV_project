"""Read-only A6 audit from synced development receipts. No model or scorer imports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[2] / "runs"
BASE = RUNS / "acquisition_crossover_20261212"
LEARNED = RUNS / "acquisition_learned_20261213"
DELAY = RUNS / "acquisition_delay_20261213"
VERSIONS = ("v5b", "v5c")
SEEDS = {17: 113, 29: 127, 43: 149}
GRID = [[m, a] for offset in range(3) for m, a in
        zip(SEEDS, np.roll(list(SEEDS.values()), -offset).tolist())]
FAMILIES = [f"cog_validation_{i:03d}" for i in range(32) for _ in range(3)]
TASKS = ("terminal", "mixed")
PANEL = ("native", "long")
GREEDY = ("terminal", "early", "mixed")
METRICS = (*GREEDY, "hit", *("stochastic_" + name for name in GREEDY))
ARCHIVE = {f"{s}_B0" for s in TASKS} | {"cold_DP"} | {
    f"{s}_{t}_{m}" for s in TASKS for t in TASKS for m in ("CE", "DP")}
TARGETS = {"cold_mixed_DP"} | {f"{s}_{t}_imitate" for s in ("cold", *TASKS) for t in TASKS}
PAFU = {"pafu_write": 1000, "pafu_rescore": 100}
FOCUS = "terminal_mixed_DP"
MAC = 110094291763200


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, where):
    if not condition:
        raise ValueError(f"Mismatch in {where}")


def close(x, y, where, tol=2e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, equal_nan=False, err_msg=str(where))


def bootstrap(seed):
    # Use counts per physical family, sharing the same resamples across all fits.
    samples = np.random.default_rng(seed).choice(32, (20_000, 32))
    counts = np.bincount((samples + 32*np.arange(20_000)[:, None]).ravel(),
                         minlength=20_000*32).reshape(-1, 32)
    return counts / 32


def compare(x, y, row, weights, label):
    delta = x - y
    close(row["seed_diff"], delta.mean(1), label)
    family = delta.reshape(-1, 32, 3).mean((0, 2))
    lo, hi = np.percentile(weights @ family, [2.5, 97.5])
    close([row["diff"], row["lo"], row["hi"]], [family.mean(), lo, hi], label)
    return hi < 0


def interval(row):
    return f"{row['diff']:+.6f} [{row['lo']:+.6f}, {row['hi']:+.6f}]"


def table(t, training=False):
    check((t["pairs"], t["queries"]) == ((60455316, 138393) if training else (1963545, 4572))
          and 0 <= t["max_terminal_error"] <= 6e-5, "forecast table")


def source(v, m):
    old = read(BASE/v/f"crossover_{m}.json")
    sig = old["fit"]["signature"]
    check((sig["variant"], sig["seed"], sig["selector"], sig["gpu"]) ==
          (v, m, SEEDS[m], "NVIDIA H200") and old["families"] == FAMILIES, (v, m))
    for split, n, meta in (("train", 2880, sig["train"]), ("validation", 96, old["development"])):
        check(meta == read(BASE/v/f"{split}_clocks.json")
              and (meta["version"], meta["split"], meta["count"]) == (v, split, n), split)
    table(old["fit"]["training_tables"], True)
    return old


def check_pairs(p, where):
    check(p.shape[-2:] == (96, 2) and np.all(p == np.floor(p)) and np.all(p[..., 0] >= 0)
          and np.all(p[..., 0] < p[..., 1]) and np.all(p[..., 1] <= 52), where)


def learned_fit(v, m, scope, meta):
    old = source(v, m)
    ref = old["fit"]["signature"]
    archive = old["fit"]["arms"]
    archive_hash = hashlib.sha256((json.dumps(old["fit"])+"\n").encode()).hexdigest()
    groups = {"archive": ARCHIVE, "pafu": set(PAFU)}
    if scope == "all":
        groups["targets"] = TARGETS
    check(meta.keys() == groups.keys(), "fit groups")
    result = {}
    for group, names in groups.items():
        raw = old if group == "archive" else read(LEARNED/v/f"{group}_{m}.json")
        fit, scores = raw["fit"], raw["scores"]
        sig, arms = fit["signature"], fit["arms"]
        label = (v, m, group)
        check(fit == meta[group] and scores.keys() == arms.keys() == names
              and raw["development"] == old["development"] and raw["families"] == FAMILIES, label)
        table(raw["validation_tables"])
        if group != "archive":
            check((sig["version"], sig["seed"], sig["selector"], sig["arm"]) == (v, m, SEEDS[m], group)
                  and sig["world"] == ref["origin"] and sig["torch"] == ref["torch"]
                  and sig["basis"] == ref["train"]["basis_sha256"] and sig["train"] == ref["train"]["input_sha256"]
                  and sig["protocol"] == digest(LEARNED/"protocol.md") and sig["crossover"] == archive_hash, label)
        if group == "pafu":
            check(sig["device"] == "cpu" and fit["teacher"]["updates"] == 5400, label)
        if group == "targets":
            table(fit["observed"], True)
            im = fit["imitation"]
            check(sig["device"] == ref["gpu"] and im["pairs"] == 60455316
                  and im["full_reference_calls"] == im["pair_checks"] == 138393, label)
        for k, score in scores.items():
            arm = arms[k]
            check(arm["seconds"] > 0 and arm["updates"] > 0, k)
            if k.startswith("cold_") and group == "targets":
                check(arm["initial_sha256"] == arms["cold_mixed_DP"]["initial_sha256"], k)
            elif k.startswith(TASKS) and not k.endswith("_B0"):
                check(arm["initial_sha256"] == archive[k.split("_")[0]+"_B0"]["sha256"], k)
            if k.endswith(("_DP", "_imitate")):
                check(arm["updates"] == 1350 and (k == "cold_DP" or arm["actual_mac"] == MAC), k)
            if k.endswith("_CE"):
                check(arm["target_mac"] == MAC and 2*abs(arm["actual_mac"]-MAC) <= arm["pool_mac"], k)
            if k in PAFU:
                check(arm["updates"] == PAFU[k], k)
            check_pairs(np.asarray(score["kept"]), k)
            values = np.array([score[t] for t in GREEDY + (() if k in PAFU else ("stochastic",))])
            check(values.shape == (3 + (k not in PAFU), 96) and np.isfinite(values).all() and np.all(values >= 0), k)
            mixed = values[:2].astype(np.float64 if k in PAFU else np.float32).mean(0)
            close(mixed, values[2], k, 0)
            result["cold_terminal_DP" if k == "cold_DP" else k] = values
    return result


def learned(scope, n):
    suffix = "" if (scope, n) == ("all", 3) else f"_{scope}_{n}"
    report = read(LEARNED/f"summary{suffix}.json")
    check((report["scope"], report["seed_pairs"], report["bootstrap"], report["draws"]) ==
          (scope, GRID[:n], 65433, 20000) and report["data"].keys() == set(VERSIONS), "learned scope")
    weights = bootstrap(65433)
    for v in VERSIONS:
        panel = report["data"][v]
        check(len(panel["fits"]) == n, v)
        fits = [learned_fit(v, m, scope, panel["fits"][i]) for i, (m, _) in enumerate(GRID[:n])]
        arms = set(fits[0])
        policies = {k for k in arms if k.endswith("_DP")}
        check(panel["controls"] == sorted(arms - policies), "learned controls")
        for j, metric in enumerate((*GREEDY, "stochastic")):
            scores = {k: np.stack([f[k][j] for f in fits]) for k in arms if j < len(fits[0][k])}
            contrasts = panel["contrasts"][metric]
            check(contrasts.keys() == policies and panel["means"][metric].keys() ==
                  panel["per_seed"][metric].keys() == scores.keys(), metric)
            for k, x in scores.items():
                close(panel["means"][metric][k], x.mean(), k)
                close(panel["per_seed"][metric][k], x.mean(1), k)
            for k, controls in contrasts.items():
                check(controls.keys() == scores.keys() - policies, (v, metric, k))
                for c, row in controls.items():
                    compare(scores[k], scores[c], row, weights, (v, metric, k, c))
    primary = report["data"]["v5c"]["contrasts"]["mixed"]
    comparisons = primary[FOCUS]
    wins = sorted(k for k, r in comparisons.items() if r["hi"] < 0)
    losses = sorted(k for k, r in comparisons.items() if r["lo"] > 0)
    unresolved = sorted(comparisons.keys() - set(wins + losses))
    delta = primary.get("cold_mixed_DP", {}).get("cold_mixed_imitate")
    expected = dict(cold_target=delta, wins=wins, losses=losses, unresolved=unresolved, sweep=not (losses or unresolved))
    check(report["primary"] == (None if suffix else expected), "learned decision")
    print(f"Verified learned{suffix} (seed pairs per rendering = {n}). Distractor mixed MSE vs trained controls,"
          f" {len(wins)}/{len(comparisons)} below zero, {len(losses)} above, {len(unresolved)} unresolved.")
    if delta:
        print("  Cold mixed observed minus imitation", interval(delta))


def delay_fit(v, m, a):
    raw = read(DELAY/v/f"{m}_{a}.json")
    old = source(v, m)
    sig, ref = raw["fit"]["signature"], old["fit"]["signature"]
    dev = raw["development"]
    label = (v, m, a)
    check((sig["version"], sig["seed"], sig["actor"]) == label and raw["families"] == FAMILIES
          and all(sig[k] == ref[k] for k in ("origin", "train", "gpu", "torch"))
          and dev["source"] == old["development"] and dev["banks"] == read(DELAY/v/"validation_banks.json")["banks"]
          and sig["banks"] == digest(DELAY/v/"train_banks.json") and sig["protocol"] == digest(DELAY/"protocol.md")
          and raw["panels"] == list(PANEL) and raw["columns"] == [*METRICS, "first", "second"], label)
    tables = raw["fit"]["tables"]
    check(tables.keys() == {"0", "5", "10", "20", "30"} and dev["tables"].keys() == set(PANEL), label)
    for t in tables.values():
        table(t, True)
    for t in dev["tables"].values():
        table(t)
    seq = np.repeat([5, 10, 20, 30], 6)
    schedules = dict(native=[0]*30, increasing=seq.tolist()+[0]*6,
                     shuffled=np.random.default_rng(20261212).permutation(seq).tolist()+[0]*6)
    logs = raw["fit"]["metrics"]
    check(len({(r["initial"], r["order"]) for r in logs.values()}) == 1
          and raw["final"].keys() == logs.keys() == raw["credit"].keys() == raw["learning"].keys() ==
          {f"{t}_{s}" for t in TASKS for s in schedules}, label)
    data = {}
    for k, log in logs.items():
        t, s = k.split("_")
        check((log["objective"], log["arm"], log["updates"], log["schedule"]) == (t, s, 1350, schedules[s])
              and len(log["hashes"]) == len(raw["learning"][k]) == 31
              and set(map(int, raw["credit"][k])) == {0, 1, 2, 5, 10, 15, 20, 25, 30}, k)
        x = data[k] = np.asarray(raw["final"][k])
        check(x.shape == (2, 96, 9) and np.isfinite(x).all() and np.all(x >= 0)
              and np.isin(x[..., 3], [0, 1]).all(), k)
        check_pairs(x[..., 7:], k)
        close(x[..., :7].mean(1), raw["learning"][k][-1], k, 1e-6)
        for i in (0, 4):
            close(x[..., i+2], x[..., i:i+2].astype(np.float32).mean(-1), k, 0)
        target = LEARNED/v/f"targets_{m}.json"
        if a == SEEDS[m] and s == "native" and (t == "terminal" or target.exists()):
            other, arm = (old, "cold_DP") if t == "terminal" else (read(target), "cold_mixed_DP")
            ref_arm = other["fit"]["arms"][arm]
            if t == "mixed":
                check((log["initial"], log["order"]) ==
                      (ref_arm["initial_sha256"], other["fit"]["order_sha256"]), label)
            close(log["train_mse"], ref_arm["mse"], label, 0)
            r = other["scores"][arm]
            close(x[0, :, 7:], r["kept"], label, 0)
            close(x[0, :, :3], np.column_stack([r[j] for j in GREEDY]), label, 0)
            close(x[0, :, 4], r["stochastic"], label, 1e-6)
    return data


def delay(n):
    name = "results" if n == 9 else f"interim_{n}"
    report = read(DELAY/f"{name}.json")
    check(report["grid"] == GRID[:n] and report["resamples"] == 20000
          and report["datasets"].keys() == set(VERSIONS), "B6 grid")
    weights = bootstrap(20261212)
    for v in VERSIONS:
        study = report["datasets"][v]
        resources = study["resources"]
        check(resources["slot_bytes"] == 1056 and resources["selector_updates_per_arm"] == 1350
              and resources["selector_mac_per_arm"] == MAC, "B6 budget")
        fits = [delay_fit(v, m, a) for m, a in GRID[:n]]
        for i, panel in enumerate(PANEL):
            for t in TASKS:
                for j, metric in enumerate(METRICS):
                    label = (v, panel, t, metric)
                    summary = study["panels"][panel][t][metric]
                    check(summary["means"].keys() == summary["by_seed"].keys() == {"native", "increasing", "shuffled"}
                          and summary["contrasts"].keys() == {"native", "shuffled"}, label)
                    scores = {}
                    for s in summary["means"]:
                        x = scores[s] = np.stack([f[f"{t}_{s}"][i, :, j] for f in fits])
                        close(x.mean(), summary["means"][s], label)
                        close(x.mean(1), summary["by_seed"][s], label)
                    passes = [compare(scores["increasing"], scores[c], row, weights, label)
                              for c, row in summary["contrasts"].items()]
                    check(summary["passes"] == all(passes), label)
    primary = report["datasets"]["v5c"]["panels"]["native"]["mixed"]["mixed"]
    print(f"Verified B6 {name} (seed pairs per rendering = {n}). Distractor mixed MSE")
    for control, row in primary["contrasts"].items():
        print(f"  Increasing minus {control}", interval(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("both", "learned", "delay"), default="both")
    parser.add_argument("--interim", action="store_true", help="Check only the named interim summaries")
    args = parser.parse_args()
    try:
        if args.panel != "delay":
            if args.interim:
                learned("all", 1)
                learned("pafu", 3)
            else:
                learned("all", 3)
        if args.panel != "learned":
            for size in ((1, 3) if args.interim else (9,)):
                delay(size)
    except FileNotFoundError as missing:
        raise SystemExit(f"Missing required receipt {missing.filename}") from None
