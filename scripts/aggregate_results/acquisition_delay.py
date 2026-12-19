"""Paired family analysis of B6 schedule transfer on development data only."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.evaluate import acquisition_delay as E
from scripts.train_scorer import acquisition_delay as D

P, X, A = D.P, D.X, D.A
KEYS = [f"{obj}_{arm}" for obj in X.OBJECTIVES for arm in D.ARMS]
CLOCKS = [str(i) for i in E.EPOCHS]


def validate(pack, args, version, seed, actor):
    fit = pack["fit"]
    sig, metrics = fit["signature"], fit["metrics"]
    if ((sig["version"], sig["seed"], sig["actor"]) != (version, seed, actor)
            or sig["code"]["train"] != P.digest(Path(D.__file__))
            or sig["banks"] != P.digest(args.out/version/"train_banks.json")
            or sig["protocol"] != P.digest(args.out/"protocol.md")
            or sig["code"]["pack"] != P.digest(Path(P.__file__))
            or sig["gpu"].find("H200") < 0
            or pack["script"] != P.digest(Path(E.__file__))
            or pack["panels"] != list(E.PANELS) or pack["columns"] != list(E.METRICS)+["first","second"]):
        raise ValueError("Wrong task or changed protocol")
    if set(fit["tables"]) != {str(t) for t in (0, *P.DELAYS)} or any(
            v["pairs"] != 60455316 or v["queries"] != 138393 or v["max_terminal_error"] > 6e-5
            for v in fit["tables"].values()):
        raise ValueError("Invalid exhaustive table")
    if any(set(v) != set(KEYS) for v in (metrics, pack["credit"], pack["final"], pack["learning"])):
        raise ValueError("Missing comparison")
    if len({(v["initial"],v["order"]) for v in metrics.values()}) != 1:
        raise ValueError("Unmatched initialization or training order")
    folder = args.work / args.out.name / version / f"wm_{seed}" / f"actor_{actor}"
    if (fit != P.read(folder/"fit.json") or P.digest(folder/"epochs.npz") != pack["scores"]
            or P.digest(folder/"diagnostics.json") != pack["full_credit"]):
        raise ValueError("Changed audit artifacts")
    with np.load(folder/"epochs.npz", allow_pickle=False) as epochs:
        for key in KEYS:
            objective, arm = key.split("_")
            m = metrics[key]
            if (m["objective"] != objective or m["arm"] != arm or m["updates"] != 1350
                    or len(m["hashes"]) != 31 or m["schedule"] != P.schedule(arm)
                    or set(pack["credit"][key]) != set(CLOCKS)):
                raise ValueError("Incomplete training or credit series")
            if P.digest(folder/key/"epoch_30.pt") != m["hashes"][-1]:
                raise ValueError("Changed deployment checkpoint")
            data = epochs[key]
            if data.shape != (31, 2, 96, 9) or not np.isfinite(data).all():
                raise ValueError("Invalid forecast series")
            np.testing.assert_array_equal(data[-1], pack["final"][key])
            np.testing.assert_allclose(data[:,:,:,:7].mean(2), pack["learning"][key], atol=1e-6)
            np.testing.assert_allclose(data[0], epochs[KEYS[0]][0], atol=1e-6)
            for k in (0, 4):
                np.testing.assert_allclose(data[..., k+2], data[..., k:k+2].mean(-1), atol=1e-6)
            if not ((data[..., 7] < data[..., 8]) & (data[..., 7] >= 0)
                    & (data[..., 8] <= 52) & np.isin(data[..., 3], (0,1))).all():
                raise ValueError("Invalid retained frames")


def contrast(scores, draws):
    by_seed = {k:x.mean(1).tolist() for k,x in scores.items()}
    diff = {k:paired(scores["increasing"]-scores[k], draws) for k in ("native","shuffled")}
    return dict(means={k:float(x.mean()) for k,x in scores.items()}, by_seed=by_seed,
                contrasts=diff, passes=all(v["hi"] < 0 for v in diff.values()))


def panel(packs, groups, draws):
    order = np.asarray(groups)
    idx = np.stack([np.flatnonzero(order == g) for g in sorted(set(groups))])
    if idx.shape != (32, 3) or any(p["families"] != groups for p in packs):
        raise ValueError("Unpaired development families")
    values = {key:np.stack([p["final"][key] for p in packs]) for key in KEYS}
    report = {}
    for j, name in enumerate(E.PANELS):
        report[name] = {}
        for objective in X.OBJECTIVES:
            metrics = {}
            for m, metric in enumerate(E.METRICS):
                scores = {arm:values[f"{objective}_{arm}"][:,j,:,m][:,idx].mean(2) for arm in D.ARMS}
                metrics[metric] = contrast(scores, draws)
            report[name][objective] = metrics
    return report


def credit(packs):
    table = {}
    for key in KEYS:
        series = table[key] = {}
        for epoch in CLOCKS:
            entries = [p["credit"][key][epoch] for p in packs]
            result = {k:float(np.mean([x[k] for x in entries])) for k,v in entries[0].items() if not isinstance(v, dict)}
            for kind in ("natural", "standard"):
                values = {k:float(np.mean([x[kind][k] for x in entries]))
                          for k in entries[0][kind] if k != "conditional_survival"}
                values["conditional_survival"] = values["survives"]/values["keep"] if values["keep"] else None
                result[kind] = values
            series[epoch] = result
    return table


def stratified(args, output, grid):
    """Retain exact delay strata for every seed without weighting long strata more."""
    path = output.with_suffix(".csv.gz")
    header = ["version", "world_model", "selector", "objective", "arm", "epoch", "delay", "pool", "episodes"]
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as stream:
        writer = csv.writer(stream)
        fields = None
        for version in P.VARIANTS:
            for seed, actor in grid:
                folder = args.work / args.out.name / version / f"wm_{seed}" / f"actor_{actor}"
                records = P.read(folder/"diagnostics.json")
                for key in KEYS:
                    for epoch in CLOCKS:
                        r = records[key][epoch]
                        if fields is None:
                            fields = r["columns"]
                            writer.writerow(header + fields + ["conditional_survival", "stochastic_final", "stochastic_early"])
                        delay = np.asarray(r["delay"])
                        if fields != r["columns"] or delay.shape != (D.PANEL,):
                            raise ValueError("Inconsistent diagnostic panel")
                        expected = np.asarray(r["expected"])
                        for pool in ("natural", "standard"):
                            data = np.asarray(r[pool])
                            for length in np.unique(delay):
                                idx = delay == length
                                values = data[idx].mean(0)
                                rate = values[1]/values[0] if values[0] else None
                                writer.writerow([version, seed, actor, *key.split("_"), epoch, length, pool,
                                                 idx.sum(), *values, rate, *expected[idx, :2].mean(0)])
    tmp.replace(path)
    return dict(path=path.name, sha256=P.digest(path))


def aggregate(args, version, grid, draws):
    packs, inputs, archived = [], {}, []
    for seed, actor in grid:
        path = args.out/version/f"{seed}_{actor}.json"
        pack = P.read(path)
        validate(pack, args, version, seed, actor)
        sig = pack["fit"]["signature"]
        if packs:
            ref = packs[0]["fit"]["signature"]
            if any(sig[k] != ref[k] for k in ("gpu","torch","code","train","banks")):
                raise ValueError("Changed conditions across seeds")
            if any(pack["development"][k] != packs[0]["development"][k] for k in ("source","diagnostics","banks")):
                raise ValueError("Different development sets")
        if sig["origin"] != inputs.setdefault(seed, sig["origin"]):
            raise ValueError("World-model checkpoint mismatch")
        if A.SEEDS[seed] == actor:
            historic = P.read(args.out.parent/P.NEUTRAL/version/f"crossover_{seed}.json")
            if (historic["families"] != pack["families"] or historic["fit"]["signature"]["origin"] != sig["origin"]
                    or historic["development"] != pack["development"]["source"]):
                raise ValueError("Incompatible native replication reference")
            old = historic["scores"]["cold_DP"]
            native = np.asarray(pack["final"]["terminal_native"])[0]
            archived.append(dict(seed=seed, changed_pairs=int(np.any(native[:,7:] != old["kept"], axis=1).sum()),
                                 max_terminal_error=float(np.abs(native[:,0]-old["terminal"]).max())))
        packs.append(pack)
    groups = P.read(args.work/X.T.SOURCE/version/"groups.json")
    study = panel(packs, groups, draws)
    heritage = {}
    for seed in inputs:
        source = P.read(args.out.parent/X.T.SOURCE/version/f"reader_{seed}.json")
        if source["train"]["checkpoint_sha256"] != inputs[seed] or source["bytes_per_slot"] != (A.RANK+2)*4+8:
            raise ValueError("Changed archival costs")
        heritage[seed] = {stage:{k:v for k,v in source["train"][stage].items() if k != "mse"}
                          for stage in ("A0","full")}
    reused = {}
    for split in P.SPLITS:
        receipt = P.read(args.out/version/f"{split}_banks.json")
        reused[split] = {k:receipt[k] for k in ("replay","encoding","seconds","job","encoder_job","replay_job")}
    native = packs[0]["fit"]["tables"]["0"]
    budget = X.budget(dict(scored_training_pools=0, scored_prefix_pools=0, train=2880), 56)
    resources = dict(reused_world_models=heritage, reused_inputs=reused, new_simulator_steps=0,
                     native_forecasts_per_grid_cell=native["pairs"], selector_updates_per_arm=budget["dp_steps"],
                     selector_mac_per_arm=budget["target_mac"], selector_parameters=A.count(D.F.R.Scorer()),
                     slot_bytes=2*((A.RANK+2)*4+8),
                     direct_training_checks=sum(len(p["fit"]["tables"])*(native["queries"]+2880) for p in packs),
                     direct_development_checks=sum(sum(t["queries"] for t in p["development"]["tables"].values())
                                                   +96 for p in packs),
                     arm_mean_seconds={key:float(np.mean([p["fit"]["metrics"][key]["seconds"] for p in packs]))
                                      for key in KEYS}, states_per_epoch=packs[0]["fit"]["states_per_epoch"],
                     train_table_seconds=sum(p["fit"]["table_seconds"] for p in packs),
                     training_pair_forecasts=sum(t["pairs"]+t.get("reference_pairs", 0)
                                                 for p in packs for t in p["fit"]["tables"].values()),
                     development_pair_forecasts=sum(t["pairs"]+t["reference_pairs"]
                                                    for p in packs for t in p["development"]["tables"].values()),
                     evaluation_seconds=sum(p["seconds"] for p in packs),
                     setup_seconds=sum(p["setup_seconds"] for p in packs),
                     scoring_seconds=sum(p["score_seconds"] for p in packs),
                     credit_seconds=sum(p["credit_seconds"] for p in packs))
    return dict(panels=study, credit=credit(packs), resources=resources, replication=archived,
                jobs=[p["job"] for p in packs])


def render(report):
    count = len(report["grid"])
    interim = count != 9
    title = "interim" if interim else "complete seed grid"
    lines = [f"# B6 · Short-to-long training on frozen A6 ({title})", "",
             f"Development only. {count} matched world-model and selector seeds per rendering, "
             "32 physical families, three siblings per family. See the [fixed protocol](protocol.md).", ""]
    principal = report["datasets"]["v5c"]["panels"]["native"]["mixed"]["mixed"]
    if interim:
        lines.append("Interim estimate only. The protocol requires all nine seed combinations for a decision.")
    elif principal["passes"]:
        lines.append("Increasing delay reduced distractor mixed MSE against both controls on the planned comparison.")
    else:
        lines.append("The planned distractor comparison did not establish lower mixed MSE against both controls.")
    lines.extend(["", "Each row measures the training objective at epoch 30 under greedy deployment. "
                  "Differences subtract the indicated control from increasing delay. Negative favors increasing. "
                  "Intervals resample families jointly over the fixed seed grid. Secondary contrasts are exploratory.", "",
                  "| Rendering | Evaluation | Objective | Native | Shuffled | Increasing | Δ vs native, 95% CI | Δ vs shuffled, 95% CI |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for v, result in report["datasets"].items():
        for panel_name, objectives in result["panels"].items():
            for objective, metrics in objectives.items():
                record = metrics[objective]
                means = record["means"]
                ds = record["contrasts"]
                lines.append(f"| {v} | {panel_name} | {objective} | {means['native']:.6f} | {means['shuffled']:.6f} | "
                             f"{means['increasing']:.6f} | {uncertainty(ds['native'])} | {uncertainty(ds['shuffled'])} |")
    lines += ["", "## Mixed training on the original queries", "",
              "Hit means the deployed pair contains any of the three display frames. "
              "The exact stochastic policy weights every legal continuation. Greedy deployment takes one at each step.", "",
              "| Rendering | Schedule | Final MSE | Earlier MSE | Mixed MSE | Hit | Stochastic mixed MSE |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for v, result in report["datasets"].items():
        m = result["panels"]["native"]["mixed"]
        for arm in D.ARMS:
            vals = {k:r["means"][arm] for k,r in m.items()}
            lines.append(f"| {v} | {arm} | {vals['terminal']:.6f} | {vals['early']:.6f} | {vals['mixed']:.6f} | "
                         f"{vals['hit']:.1%} | {vals['stochastic_mixed']:.6f} |")
    lines += ["", "## Credit at the last display frame", "",
              "Mixed training, epoch 30. Natural occupancies weight arrival in each incoming pair. "
              "The fixed pool always contains frames 0 and 1 before the new frame arrives. "
              "Survival conditions on keeping this specific display frame initially. "
              "The norm covers the complete trajectory gradient before clipping. These measurements use 24 training families.", "",
              "| Rendering | Schedule | Pool | Acceptance | Survival | Final gain | Earlier penalty | Gradient norm |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for v, result in report["datasets"].items():
        for arm in D.ARMS:
            x = result["credit"]["mixed_"+arm]["30"]
            for pool in ("natural","standard"):
                r = x[pool]
                cond = r["conditional_survival"]
                text = "undefined" if cond is None else f"{cond:.1%}"
                lines.append(f"| {v} | {arm} | {pool} | {r['keep']:.1%} | {text} | {r['final_gain']:.6f} | "
                             f"{r['early_penalty']:.6f} | {x['parameter_norm']:.3g} |")
    shared = report["datasets"]["v5c"]["resources"]
    lines += ["", "## Accounting", "",
              f"Each selector has {shared['selector_parameters']:,} parameters and two retained slots totaling "
              f"{shared['slot_bytes']:,} bytes in addition to the common recent window. "
              f"All arms use {shared['selector_updates_per_arm']:,} updates and "
              f"{shared['selector_mac_per_arm']:,} linear-layer multiply-accumulates in those updates. "
              f"Each epoch includes {shared['states_per_epoch']['legal']:,} reachable decision nodes. "
              "The scheduler and gradient checks are outside that update count.", "",
              f"Native alone requires {shared['native_forecasts_per_grid_cell']:,} training pair forecasts per "
              "seed combination in addition to the archived terminal table. The full study also computes four "
              "modified tables and independently checks their terminal values. Both variable schedules share "
              "that bank. Each pair forecast emits two horizons. The table counts exclude direct FIFO verification "
              "calls, recorded separately in the accompanying JSON. We reused simulator replays and I-JEPA "
              "encodings. This transfer required zero new simulator interactions.", "",
              "| Rendering | Training pair forecasts | Development pair forecasts | Table seconds | Epoch scoring seconds | Credit seconds |",
              "|---|---:|---:|---:|---:|---:|"]
    for v, result in report["datasets"].items():
        r = result["resources"]
        lines.append(f"| {v} | {r['training_pair_forecasts']:,} | {r['development_pair_forecasts']:,} | "
                     f"{r['train_table_seconds']:.1f} | {r['scoring_seconds']:.1f} | {r['credit_seconds']:.1f} |")
    lines.extend(["", "The [per-delay archive]("+report["strata"]["path"]+") contains the local terms by "
                  "training epoch, seed, schedule, trajectory delay and pool. Stochastic risk columns refer to "
                  "the original policy from the start of the trajectory. The fixed pool changes the local "
                  "diagnostic only.", "", "Moving the display to reset changes initial competition for slots. "
                  "These measurements cover forecast error on reused development families. "
                  "They cannot establish generalization to new families or improved physical decisions.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    for name in ("work", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--pairs", type=int, choices=range(1, 10), default=9)
    args = parser.parse_args()
    grid = [D.identity(2*i)[1:] for i in range(args.pairs)]
    draws = np.random.default_rng(20261212).integers(0, 32, (20000, 32))
    datasets = {v:aggregate(args, v, grid, draws) for v in P.VARIANTS}
    report = dict(grid=grid, resamples=len(draws), datasets=datasets, script=P.digest(Path(__file__)))
    output = args.out / ("results" if args.pairs == 9 else f"interim_{args.pairs}")
    report["strata"] = stratified(args, output, grid)
    rendered = render(report)
    X.write_json(output.with_suffix(".json"), report)
    output.with_suffix(".md").write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
