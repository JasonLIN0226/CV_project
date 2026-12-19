"""Audit the post hoc mixed-start PushT comparison using H200 development receipts only."""
import json
from pathlib import Path

import numpy as np

import acquisition_extended_panel as E

S, H = E.S, E.H
OUT = H.RUNS / "acquisition_mixed_start_20261213"
DRIVER = "scripts/train_scorer/acquisition_mixed_start.py"
EXACT, SAMPLE = "mixed_mixed_DP", "mixed_mixed_sampled"
METRICS = {"mixed": "Greedy mixed", "early": "Greedy earlier", "terminal": "Greedy final",
           "stochastic": "Stochastic final"}
NAMES = {"v5b": "Clean", "v5c": "Distractors"}


def checked_seed(version, seed):
    path = OUT / version / f"sampled_{seed}.json"
    old = H.source(version, seed)
    archive = old["fit"]
    target = H.read(H.LEARNED / version / f"targets_{seed}.json")
    prior = H.read(S.ROOT / version / f"sampled_{seed}.json")
    clocks = H.read(H.RUNS / "acquisition_transfer_20261212" / version / f"transfer_{seed}.json")
    packet = H.read(path)
    fit, previous = packet["fit"], prior["fit"]
    sig = fit["signature"]
    label = (version, seed)
    H.check(fit["arms"].keys() == packet["scores"].keys() == {SAMPLE}, label)
    H.check(packet["families"] == clocks["families"] == old["families"] == H.FAMILIES
            and packet["development"] == prior["development"] == target["development"] == old["development"]
            and clocks["validation_sha256"] == packet["development"]["input_sha256"]
            and clocks["fit"]["origin"] == archive["signature"]["origin"]
            and clocks["fit"]["checkpoints"] == archive["signature"]["frozen"], (label, "data"))
    q = np.asarray(clocks["terminal"]["clocks"])
    H.check(q.shape == (96,) and q.dtype.kind in "iu" and np.all(q > 6)
            and int((q-5).sum()) == old["development"]["queries"], (label, "clocks"))
    code = dict(previous["signature"]["code"])
    code[DRIVER] = H.digest(H.RUNS.parent / DRIVER)
    H.check(sig == dict(previous["signature"], code=code, protocol=H.digest(OUT / "protocol.md"))
            and (sig["version"], sig["seed"], sig["selector"], sig["arm"], sig["device"]) ==
            (version, seed, H.SEEDS[seed], "sampled", "NVIDIA H200"), (label, "signature"))
    H.check(fit["order_sha256"] == previous["order_sha256"] == target["fit"]["order_sha256"]
            and 0 <= fit["gradient_max_difference"] <= 1e-12, (label, "training order or gradient"))
    H.table(fit["observed"], True)
    H.table(packet["validation_tables"])
    start = archive["arms"]["mixed_B0"]
    exact, sampled = archive["arms"][EXACT], fit["arms"][SAMPLE]
    H.check(start["sha256"] == exact["initial_sha256"] == sampled["initial_sha256"]
            == archive["arms"]["mixed_mixed_CE"]["initial_sha256"]
            == target["fit"]["arms"]["mixed_mixed_imitate"]["initial_sha256"]
            and sampled["parameters"] == 329985 and sampled["paths"] == 16
            and sampled["sampled_paths"] == 16*30*2880 and sampled["uniform_seed"] == H.SEEDS[seed]+51000
            and 0 <= sampled["capture_max_error"] < np.inf, (label, "sampled estimator"))
    for arm in (exact, sampled):
        curve = np.asarray(arm["mse"])
        H.check(arm["updates"] == 1350 and arm["actual_mac"] == H.MAC
                and 0 < arm["seconds"] < np.inf and curve.shape == (30,) and np.isfinite(curve).all()
                and np.all(curve >= 0) and len(arm["sha256"]) == 64, (label, "fit"))
    ref, row = old["scores"][EXACT], packet["scores"][SAMPLE]
    for score in (ref, row):
        kept = np.asarray(score["kept"])
        H.check_pairs(kept, label)
        H.check(kept.shape == (96, 2) and np.all(kept[:, 1] <= q-4)
                and 0 <= score["factorized_changes"] <= 96, (label, "deployment"))
        values = np.array([score[k] for k in METRICS])
        H.check(values.shape == (4, 96) and np.isfinite(values).all() and np.all(values >= 0), label)
        H.close(score["mixed"], np.array([score["terminal"], score["early"]], np.float32).mean(0), label, 0)
    same = (np.asarray(ref["kept"]) == row["kept"]).all(1)
    H.close(np.asarray(ref["terminal"])[same], np.asarray(row["terminal"])[same], (label, "same pair"), 5e-5)
    record = dict(seed=seed, selector=H.SEEDS[seed], exact=exact, sampled=fit, start=start,
                  sampled_receipt=H.digest(path), exact_receipt=H.digest(H.BASE / version / f"crossover_{seed}.json"),
                  exact_table=archive["training_tables"], differing_pairs=int((~same).sum()),
                  factorized_changes=[ref["factorized_changes"], row["factorized_changes"]])
    return ref, row, record


def extend(version, original, archived, weights):
    panel = E.panel(version, original, weights)
    H.check(panel["controls"] == archived["controls"] and panel["policies"].keys() == archived["policies"].keys(),
            (version, "prior coverage"))
    for key, mean in panel["means"].items():
        H.close(mean, archived["means"][key], (version, key))
    runs = [checked_seed(version, seed) for seed in H.SEEDS]
    metrics = {}
    for metric in METRICS:
        a, b = [np.array([run[i][metric] for run in runs]) for i in (0, 1)]
        contrast = E.summarize(a-b, weights)
        H.compare(a, b, contrast, weights, metric)
        metrics[metric] = dict(exact=a.mean(), sampled=b.mean(), exact_by_seed=a.mean(1).tolist(),
                               sampled_by_seed=b.mean(1).tolist(), contrast=contrast)
    new = np.array([run[1]["mixed"] for run in runs])
    panel["means"][SAMPLE] = float(new.mean())
    panel["controls"] = sorted(panel["controls"] + [SAMPLE])
    H.check(len(set(panel["controls"])) == 17 and len(panel["policies"]) == 6, "expanded panel")
    fits = [H.learned_fit(version, m, "all", original["fits"][i]) for i, m in enumerate(H.SEEDS)]
    for policy, row in panel["policies"].items():
        for key, prior in row["contrasts"].items():
            saved = archived["policies"][policy]["contrasts"][key]
            for name, value in prior.items():
                H.close(value, saved[name], (version, policy, key, name))
        score = np.array([f[policy][2] for f in fits])
        contrast = row["contrasts"][SAMPLE] = E.summarize(score-new, weights)
        H.compare(score, new, contrast, weights, (version, policy))
        if policy == EXACT:
            H.close(contrast["family"], metrics["mixed"]["contrast"]["family"], "focus contrast")
        values = row["contrasts"]
        row["wins"] = [k for k, r in values.items() if r["hi"] < 0]
        row["losses"] = [k for k, r in values.items() if r["lo"] > 0]
        row["unresolved"] = [k for k, r in values.items() if r["lo"] <= 0 <= r["hi"]]
        row["lowest_mean"] = panel["means"][policy] < min(panel["means"][k] for k in panel["controls"])
        H.check(values.keys() == set(panel["controls"]), (version, policy, "coverage"))
    panel.update(matched=metrics, fits=[run[2] for run in runs])
    return panel


def aggregate():
    S.main()
    previous = H.read(S.ROOT / "extended.json")
    learned = H.LEARNED / "summary.json"
    H.check(previous["original_sha"] == H.digest(learned) and previous["sampled_sha"] == H.digest(S.ROOT / "summary.json")
            and previous["seed_pairs"] == H.GRID[:3] and previous["bootstrap"] == 65433
            and previous["draws"] == 20000, "original 16-control comparison")
    original, weights = H.read(learned)["data"], H.bootstrap(65433)
    data = {v: extend(v, original[v], previous["by_rendering"][v], weights) for v in NAMES}
    return dict(bootstrap=65433, draws=len(weights), seed_pairs=H.GRID[:3], families=H.FAMILIES, post_hoc=True,
                by_rendering=data, prior_sha=H.digest(S.ROOT / "extended.json"), protocol=H.digest(OUT / "protocol.md"),
                report_sha=H.digest(Path(__file__)))


def render(summary):
    lines = ["# Does exact credit help from the mixed-supervised start?", "",
             "This post hoc comparison follows the [16-control development panel](../acquisition_sampled_20261213/extended.md). "
             "The clean result motivated adding the missing sampled-gradient control. The original decisions stand. "
             "[Protocol](protocol.md) · [Contrasts and fit receipts](summary.json)", "",
             "Both policies start from the same supervised weights and minimize observed-future error under their own "
             "later deletions. Exact DP sums over reachable pairs. REINFORCE samples 16 paths per history. "
             "Mixed MSE weights the final forecast and mean earlier forecast equally, each averaging +6 and +12. "
             "Negative differences favor exact DP.", ""]
    for version, name in NAMES.items():
        panel = summary["by_rendering"][version]
        rows, means = panel["matched"], panel["means"]
        delta = rows["mixed"]["contrast"]
        verdict = "favors exact DP" if delta["hi"] < 0 else (
            "favors sampled gradients" if delta["lo"] > 0 else "is inconclusive")
        focus = panel["policies"][EXACT]
        lines += ["## "+name, "", f"The matched greedy mixed comparison {verdict} at {H.interval(delta)}. "
                  f"From this start, exact DP had lower mixed error than {len(focus['wins'])} of 17 controls, "
                  f"higher error than {len(focus['losses'])} and {len(focus['unresolved'])} unresolved comparisons.", "",
                  "| Forecast MSE | Exact | Sampled | Exact − sampled [95%] |",
                  "|---|---:|---:|---:|"]
        for metric, label in METRICS.items():
            x = rows[metric]
            lines.append(f"| {label} | {x['exact']:.6f} | {x['sampled']:.6f} | {H.interval(x['contrast'])} |")
        lines += ["", "Differences below use greedy exact minus sampled MSE.", "",
                  "| World model / selector | Exact mixed | Sampled mixed | Mixed Δ | Earlier Δ | Final Δ | Different final pairs / 96 | Fit seconds exact / sampled |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for i, fit in enumerate(panel["fits"]):
            x = rows["mixed"]
            lines.append(f"| {fit['seed']} / {fit['selector']} | {x['exact_by_seed'][i]:.6f} | "
                         f"{x['sampled_by_seed'][i]:.6f} | {delta['seed_diff'][i]:+.6f} | "
                         f"{rows['early']['contrast']['seed_diff'][i]:+.6f} | "
                         f"{rows['terminal']['contrast']['seed_diff'][i]:+.6f} | {fit['differing_pairs']} | "
                         f"{fit['exact']['seconds']:.1f} / {fit['sampled']['arms'][SAMPLE]['seconds']:.1f} |")
        lines += ["", "### Greedy mixed error against 17 trained control configurations", "",
                  "| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved | Policy − new control [95%] |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key in sorted(panel["policies"], key=means.get):
            row = panel["policies"][key]
            lines.append(f"| {E.pretty(key)} | {means[key]:.6f} | {len(row['wins'])} | {len(row['losses'])} | "
                         f"{len(row['unresolved'])} | {H.interval(row['contrasts'][SAMPLE])} |")
        lines.append("")
    lines += ["## Scope and uncertainty", "",
              "The paired 95% percentile intervals use 20,000 common resamples of 32 reused development families "
              "with seed 65433. Three siblings and three matched fits are averaged inside each family. The intervals "
              "condition on these fits. They are unadjusted for multiple comparisons or choosing this start after "
              "seeing clean results. Lower and higher require an interval excluding zero.", "",
              f"The matched fits each use {H.MAC:,} selector linear multiply-accumulates over 1,350 H200 updates "
              "after shared supervised training. Both compute all candidate logits. Sampled training adds two "
              "verification passes. Each training table covers 60,455,316 pair forecasts at 138,393 queries. "
              "Fit times exclude table preparation and supervised initialization. Both use two older slots "
              "(1,056 bytes with metadata), four recent frames and zero world-model calls per deletion.", "",
              "The expanded counts include multiple schedules and starts of the same method. Only the mixed "
              "supervision and mixed feedback row shares both the new control's start and loss. PaFu-KV uses "
              "different inputs, architecture and compute. The comparisons address logged forecast error. "
              "Physical decision quality and independent replication remain open.", ""]
    return "\n".join(lines)


def main():
    outputs = OUT / "summary.json", OUT / "results.md"
    if any(path.exists() for path in outputs):
        raise FileExistsError("Preserving existing report")
    for version in NAMES:
        for seed in H.SEEDS:
            path = OUT / version / f"sampled_{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
    summary = aggregate()
    payload = json.dumps(summary, indent=2, allow_nan=False)+"\n", render(summary)
    for path, text in zip(outputs, payload):
        with path.open("x") as handle:
            handle.write(text)
        print(path)


if __name__ == "__main__":
    main()
