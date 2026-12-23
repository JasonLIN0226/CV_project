"""Report verified fits of the shared sampled selector, including incomplete runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SEEDS = {17: 113, 29: 127, 43: 149}
BOOT, DRAWS = 190920, 20_000
TASKS = {
    "gate/both": ("Cued turn", 1024, 256, 2),
    "motion/stats": ("Motion after occlusion", 1024, 1024, 2),
    "pusht/clean": ("PushT, clean", 2880, 96, 3),
    "pusht/distractors": ("PushT, distractors", 2880, 96, 3),
    "fetch/pickup": ("Modified FetchSlide", 2304, 8192, 128),
}
GATE_VALIDATION = "gate/validation"
PRIMARY_COUNT = len(TASKS) * len(SEEDS)
TASKS[GATE_VALIDATION] = ("Cued turn, preliminary validation", 1024, 192, 2)
RATES = {"route_accuracy", "route_accuracy_3", "route_accuracy_6", "cue_kept",
         "cue_pair", "success", "stochastic_success", "both_roles"}
LABELS = {"risk": "Greedy loss", "stochastic_risk": "Stochastic loss", "success": "Greedy success",
          "stochastic_success": "Stochastic success", "terminal": "Final MSE", "early": "Earlier MSE",
          "terminal_6": "Final MSE +6", "terminal_12": "Final MSE +12", "cue_pair": "Both cues retained",
          "route_accuracy": "Route accuracy", "route_accuracy_3": "Route +3", "route_accuracy_6": "Route +6",
          "cue_kept": "Cue retained", "mse_3": "MSE +3", "mse_6": "MSE +6", "both_roles": "Both roles retained"}
PUSH = {
    "controls": {"full": "Full history", "masked": "Masked archive", "A0": "Recent frames only",
                 "A-empty": "Separately trained empty archive", "uniform": "Uniform reservoir", "fifo": "FIFO"},
    "learned_terminal": {"terminal_mixed_DP": "Exact gradient, supervised start",
                         "terminal_mixed_imitate": "Full-forecast imitation, supervised start",
                         "terminal_mixed_CE": "Continued supervision",
                         "terminal_mixed_sampled": "Cached sampled gradient, supervised start"},
    "learned_cold": {"cold_mixed_DP": "Exact gradient, random start",
                     "cold_mixed_imitate": "Full-forecast imitation, random start",
                     "cold_mixed_sampled": "Cached sampled gradient, random start"},
    "extra_pafu": {"pafu_write": "PaFu-KV write once", "pafu_rescore": "PaFu-KV rescoring",
                   "pafu_write_balanced": "PaFu-KV write once, all queries",
                   "pafu_rescore_balanced": "PaFu-KV rescoring, all queries"},
    "space": {"space_paper": "SPACE, reservoir continuation", "space_held": "SPACE, last command",
              "weaver_sparse": "WEAVER sparse"},
    **{"extra_" + key: {key: title} for key, title in {
        "fm_ijepa_online": "FrameMorrow online, I-JEPA", "fm_dinov2_online": "FrameMorrow online, DINOv2",
        "fm_ijepa_published": "FrameMorrow full prefix, I-JEPA", "fm_dinov2_published": "FrameMorrow full prefix, DINOv2",
        "pacc_full": "Compress to Remember, full prefix", "pacc_recurrent": "Compress to Remember, recurrent",
    }.items()},
}
FETCH = {
    "future_regret": "Fitted future regret", "fixed_regret": "Fitted fixed survivors",
    "kl_regret": "Fitted KL regret", "warm_imitation": "Neural imitation, supervised start",
    "warm_exact_regret": "Exact regret, supervised start", "cold_exact_regret": "Exact regret, random start",
    "cold_imitation": "Neural imitation, random start", "base": "Supervised initialization",
    "warm_sample4": "Cached sampled regret, supervised start, K=4",
    "warm_sample40": "Cached sampled regret, supervised start, K=40",
    "cold_sample4": "Cached sampled regret, random start, K=4",
    "cold_sample40": "Cached sampled regret, random start, K=40",
    "gru": "Two-byte GRU", "coverage": "Coverage rule", "peak": "Peak rule", "dp": "Arrival model",
    "fifo": "FIFO", "reservoir": "Reservoir", "recent": "Recent only", "full": "Full history",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def fit(root, task, seed):
    folder = root / "fits" / task / str(seed)
    meta = read(folder / "scores.json")
    _, n, m, siblings = TASKS[task]
    check((meta["env"] + "/" + meta["variant"], meta["seed"], meta["actor_seed"], meta["smoke"],
           meta["ntrain"], meta["neval"], meta["budget"], meta["width"], meta["paths"], meta["batch_size"])
          == (task, seed, SEEDS[seed], False, n, m, 2, 128, 16, 64), "Wrong fit identity or settings")
    check([x["epoch"] for x in meta["history"]] == list(range(1, 31)), "Incomplete training")
    check(meta["sources"]["protocol.md"] == digest(root / "protocol.md"), "Changed protocol")
    if task == "gate/both":
        work = Path(os.environ.get("GATE_HOLDOUT", Path.home() / "cv-query-weights-20261220/unified_gate_v1"))
        check(meta["holdout"] == read(work / "reference.json")["holdout"] == digest(work / "manifest.json"),
              "Gate policy evaluation and holdout reference used different scenes")
    for field, name in (("records", "records.npz"), ("policy", "policy.pt")):
        check(meta[field] == digest(folder / name), f"Changed {name}")
    check(0 < meta["forecasts"] <= meta["visits"] <= meta["decisions"], "Invalid training counts")
    if task.startswith("pusht/"):
        check(meta["visits"] == meta["decisions"], "PushT requires feedback at every decision")
    else:
        check(meta["visits"] == n*30*16, "Expected one terminal query per sampled trajectory")
    r = arrays(folder / "records.npz")
    check(all(v.shape[0] == m and np.isfinite(v).all() for v in r.values()), "Invalid evaluation array")
    np.testing.assert_array_equal(r["row"], np.arange(n, n+m))
    _, count = np.unique(r["group"], return_counts=True)
    check(np.all(count == siblings), "Broken statistical units")
    kept = r["kept"]
    check(kept.shape == (m, 2) and (kept[:, 0] >= 0).all() and (kept[:, 1] > kept[:, 0]).all()
          and np.all(kept[:, 1] < r["steps"]+2), "Illegal retained pair")
    if task.startswith("gate/"):
        if task == GATE_VALIDATION:
            check(np.all(r["steps"] == 23), "Expected 25 eligible validation frames")
            np.testing.assert_array_equal(np.unique(r["group"]), np.arange(512, 608))
        else:
            np.testing.assert_array_equal(r["steps"], np.repeat([23, 39], 128))
            np.testing.assert_array_equal(r["group"], np.repeat(np.arange(512, 640), 2))
        np.testing.assert_allclose(r["risk"], (r["mse_3"] + r["mse_6"])/2, atol=1e-6)
    elif task.startswith("pusht/"):
        np.testing.assert_allclose(r["final_loss"], r["terminal"], atol=1e-5, rtol=1e-5)
        r["early"] = 2*r["risk"] - r["final_loss"]
    elif task == "fetch/pickup":
        np.testing.assert_array_equal(r["group"], np.arange(m)//128)
        check(np.all(r["steps"] == 14), "Wrong number of probes")
        np.testing.assert_array_equal(r["success"], 1-r["risk"])
        r["stochastic_success"] = 1-r["stochastic_risk"]
    if not task.startswith("pusht/"):
        np.testing.assert_array_equal(r["risk"], r["final_loss"])
    return {k: v for k, v in meta.items() if k != "history"}, r


def push_refs(task, data):
    version = "v5b" if task.endswith("clean") else "v5c"
    runs = Path(os.environ.get("PUSHT_QUERY_RUNS", Path.home() / "cv-query-shift-20261220/runs"))
    work = Path(os.environ.get("PUSHT_WORK_ROOT", Path.home() / "cv-query-weights-20261220"))
    names = read(Path(os.environ["BM_SCRATCH"]) / "reproduction/acquisition_pusht_20261212" / version / "groups.json")
    groups = np.unique(names, return_inverse=True)[1]
    methods = {}
    for seed, r in data.items():
        suffix = Path("pusht_query_shift_20261220") / version / str(seed) / "balanced"
        world = digest(work / suffix / "reader.pt")
        check(world == read(runs / suffix / "world.json")["sha256"], "Changed all-query checkpoint")
        for stage, targets in PUSH.items():
            item = read(runs / suffix / (stage + ".json"))
            check((item["condition"], item["version"], item["seed"], item["actor"], item["world"], item["stage"])
                  == ("balanced", version, seed, SEEDS[seed], world, stage), "Wrong baseline identity")
            if stage == "controls":
                check(names == item["meta"]["groups"], "Changed PushT validation order")
                np.testing.assert_array_equal(groups, r["group"])
                np.testing.assert_array_equal(item["meta"]["q"], r["steps"] + 5)
            for key, label in targets.items():
                metrics = item["methods"][key]
                early = np.asarray(metrics["early"], float)
                final = np.asarray(metrics["terminal"], float)
                check(early.shape == final.shape == (96,), f"Bad PushT scores for {key}")
                methods.setdefault(label, []).append((early + final)/2)
    return {"risk": {name: np.mean(x, axis=0) for name, x in methods.items()}}


def fetch_refs(archive, data):
    path = Path(os.environ.get("UNIFIED_FETCH_TEST", archive / "runs/fetch_critic_20261219/actions.npz"))
    check(digest(path) == "13d8f2663d25f15384752a5227ee8c3d3d8e3cd1529c10f8d42d70062499ba41",
          "FetchSlide comparison requires the original physical fixtures")
    with np.load(path, allow_pickle=False) as bank:
        y = bank["y"]
        for r in data.values():
            u = r["command"]
            check(np.all((u >= 0) & (u < 64)), "Out-of-range command")
            np.testing.assert_array_equal(y[np.arange(8192), u], r["success"])
        refs = {}
        for key, label in FETCH.items():
            by_fixture = bank["fixture_" + key]
            check(by_fixture.shape == (64,), "Missing FetchSlide fixture results")
            refs[label] = np.repeat(by_fixture, 128)
    return {"success": refs}


def gate_refs(root, task, data, fits, issues):
    preliminary = task == GATE_VALIDATION
    work = Path(os.environ.get("GATE_HOLDOUT", Path.home() / "cv-query-weights-20261220/unified_gate_v1"))
    base = root / "baselines" / task
    pending = [s for s in data if not (base / str(s) / "scores.json").exists()]
    if preliminary and pending:
        issues.append(f"Preliminary Gate validation controls pending for seeds {pending}.")
        return {}
    if preliminary:
        assets = Path(os.environ["BM_SCRATCH"]) / "gate_team/root"
        pins = {"dataset": digest(assets / "dataset/manifest.json"),
                "feature_index": digest(assets / "features/index.json"),
                "decoder": digest(assets / "probes/gate_state_decoder.npz")}
    else:
        manifest = read(work / "reference.json")
    controls = {"cost": "Local deletion labels", "similarity": "Future similarity"}
    if pending:
        issues.append(f"Gate full-history, recent and recurrent controls pending for seeds {pending}.")
    else:
        controls.update(full="Full history", recent="Recent frames only",
                        compressor="Recurrent compression, all 10 starts")
    refs = {}
    for seed, r in data.items():
        if preliminary:
            pins.update(predictor=digest(assets / f"predictor/gate/seed_{seed}/best.pt"),
                        adapter=fits[str(seed)]["sources"]["unified_gate.py"])
            a = {}
        else:
            path = work / f"reference_{seed}.npz"
            source = manifest["seeds"][str(seed)]
            check(digest(path) == source["sha256"], "Changed Gate replay")
            a = arrays(path)
            pins = dict(holdout=manifest["holdout"], reference=source["sha256"], predictor=source["predictor"])
        if not pending:
            folder = base / str(seed)
            info = read(folder / "scores.json")
            src = info["sources"]
            check((info["env"] + "/" + info["variant"], info["seed"]) == (task, seed)
                  and all(src[k] == h for k, h in pins.items()), "Wrong Gate cohort or assets")
            for key in ("records", "compressor_restarts"):
                check(digest(folder / (key + ".npz")) == info[key], "Changed Gate reference scores")
            scores = arrays(folder / "records.npz")
            for key in a:
                np.testing.assert_array_equal(scores[key], a[key])
            trials = arrays(folder / "compressor_restarts.npz")
            np.testing.assert_array_equal(trials["row"], r["row"])
            np.testing.assert_array_equal(trials["restarts"], np.arange(1, 11))
            for key in ("risk", "route_accuracy"):
                np.testing.assert_allclose(trials[key].mean(0), scores["compressor_"+key])
            a = scores
        for k in ("row", "group", "steps"):
            np.testing.assert_array_equal(r[k], a[k])
        for key in ("risk", "route_accuracy", "cue_kept"):
            for prefix, label in controls.items():
                if key == "cue_kept" and prefix not in ("cost", "similarity"):
                    continue
                refs.setdefault(key, {}).setdefault(label, []).append(a[f"{prefix}_{key}"])
    return {k: {name: np.mean(x, axis=0) for name, x in rows.items()} for k, rows in refs.items()}


def motion_refs(archive, data):
    manifest = read(Path(os.environ["BM_SCRATCH"]) / "motion_v2_fresh/scenes/dataset/manifest.json")
    records = sorted((r for r in manifest["records"] if 1312 <= r["scene_index"] < 1824),
                     key=lambda r: r["scene_index"])
    for r in data.values():
        np.testing.assert_array_equal(r["group"], [item["scene_index"] for item in records])
        np.testing.assert_array_equal(r["steps"] + 5, [item["query"] for item in records])
    folder = archive / "runs/matched_targets_20261210/motion"

    def matched(filename):
        a = arrays(folder / filename)
        np.testing.assert_array_equal(a["ids"], [item["id"] for item in records])
        np.testing.assert_array_equal(a["pairs"], [item["pair"] for item in records])
        return a

    full = matched("full_history_check2.npz")
    np.testing.assert_array_equal(full["horizons"], [3, 6])
    check(full["losses"].shape == (3, 1024, 2), "Wrong Motion full-history cohort")
    loss = {"Full history": full["losses"].mean((0, 2))}
    cues = {}
    for stage, controls in (("motion", {"real": "Exact policy gradient", "imitation": "Full-forecast imitation"}),
                            ("pafu", {"pafu_fresh": "PaFu-KV, matched training scenes"})):
        fits = [matched(f"{stage}_seed{s}.npz") for s in data]
        for k, name in controls.items():
            loss[name] = np.mean([a[k+"_loss"] for a in fits], axis=(0, 2))
            cues[name] = np.mean([(a[k+"_kept"] == a["cue"]).all(1) for a in fits], axis=0)
    return {"risk": loss, "cue_pair": cues}


def panel(data, mask, refs):
    unit, inverse, counts = np.unique(next(iter(data.values()))["group"][mask], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(BOOT).integers(len(unit), size=(DRAWS, len(unit)))

    def reduce(x):
        x = np.asarray(x, dtype=float)
        check(x.shape == mask.shape and np.isfinite(x).all(), "Invalid comparison scores")
        return np.bincount(inverse, weights=x[mask]) / counts

    def ci(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))

    metrics, comparisons = {}, {}
    for key in LABELS:
        if key not in next(iter(data.values())):
            continue
        by_seed = {s: reduce(r[key]) for s, r in data.items()}
        ours = np.mean(list(by_seed.values()), axis=0)
        metrics[key] = dict(**ci(ours), by_seed={str(s): float(x.mean()) for s, x in by_seed.items()})
        for name, x in refs.get(key, {}).items():
            baseline = reduce(x)
            delta = ci(ours - baseline)
            if key in RATES:
                # Changing the averaging order over seeds and siblings can leave
                # a few ulps in a rate contrast whose exact value is zero.
                tol = 32 * np.finfo(np.float64).eps
                delta = {k: (0.0 if abs(v) <= tol else v) for k, v in delta.items()}
            sign = 1 if key in RATES else -1
            flag = ("better" if min(sign*delta["lo"], sign*delta["hi"]) > 0 else
                    "worse" if max(sign*delta["lo"], sign*delta["hi"]) < 0 else "inconclusive")
            comparisons.setdefault(key, {})[name] = dict(baseline=float(baseline.mean()), delta=delta, result=flag)
    return dict(units=len(unit), rows=int(mask.sum()), metrics=metrics, comparisons=comparisons)


def summarize(root, archive):
    report = dict(bootstrap_seed=BOOT, draws=DRAWS, protocol=digest(root / "protocol.md"),
                  tasks={}, missing=[], issues=[], missing_validation=[], validation_notes=[])
    common = {}
    for task in TASKS:
        preliminary = task == GATE_VALIDATION
        item = report["tasks"][task] = dict(fits={}, panels={}, preliminary=preliminary)
        data = {}
        for seed in SEEDS:
            if not (root / "fits" / task / str(seed) / "scores.json").exists():
                report["missing_validation" if preliminary else "missing"].append(f"{task}/{seed}")
                continue
            meta, r = fit(root, task, seed)
            for name, h in meta["sources"].items():
                check(common.setdefault(name, h) == h, f"Different versions of {name} across fits")
            if data:
                for key in ("row", "steps", "group"):
                    np.testing.assert_array_equal(next(iter(data.values()))[key], r[key])
            data[seed] = r
            item["fits"][str(seed)] = meta
        if len(data) != len(SEEDS):
            continue
        try:
            if task.startswith("pusht/"):
                refs = push_refs(task, data)
            elif task == "fetch/pickup":
                refs = fetch_refs(archive, data)
            elif task == "motion/stats":
                refs = motion_refs(archive, data)
            else:
                notes = report["validation_notes"] if preliminary else report["issues"]
                refs = gate_refs(root, task, data, item["fits"], notes)
        except (FileNotFoundError, ValueError, KeyError, AssertionError) as exc:
            report["issues"].append(f"{task} comparisons unavailable. {str(exc)[:240]}")
            refs = {}
        steps = next(iter(data.values()))["steps"]
        lengths = (25,) if preliminary else (25, 41) if task == "gate/both" else (None,)
        for length in lengths:
            mask = steps == length-2 if length else np.ones(len(steps), bool)
            item["panels"][str(length or "all")] = panel(data, mask, refs)
    primary = report["tasks"]["gate/both"]["fits"]
    validation = report["tasks"][GATE_VALIDATION]["fits"]
    shared = primary.keys() & validation.keys()
    for seed in shared:
        check(primary[seed]["policy"] == validation[seed]["policy"]
              and primary[seed]["training_variant"] == "validation"
              and primary[seed]["validation_records"] == validation[seed]["records"],
              f"Gate validation and holdout used different fits for {seed}")
    report["primary_evaluations"] = PRIMARY_COUNT - len(report["missing"])
    report["preliminary_evaluations"] = len(validation)
    report["training_fits"] = report["primary_evaluations"] + len(validation) - len(shared)
    report["complete"] = not report["missing"] and not report["issues"]
    return report


def fmt(key, x, signed=False):
    sign = "+" if signed else ""
    return f"{100*x:{sign}.2f}" if key in RATES else f"{x:{sign}.6f}"


def interval(key, value, signed=False):
    a, b, c = (fmt(key, value[k], signed) for k in ("mean", "lo", "hi"))
    return f"{a} [{b}, {c}]"


def markdown(report):
    lines = ["# One sampled eviction policy across four tasks", "",
             f"{report['training_fits']} of {PRIMARY_COUNT} training runs and "
             f"{report['primary_evaluations']} of {PRIMARY_COUNT} primary evaluations verified. "
             f"Preliminary Gate validation covers {report['preliminary_evaluations']} of 3 fits. "
             "Evaluation of the same weights on both Gate splits counts as one fit. "
             "Only complete three-seed panels receive intervals.",
             "", "We average siblings and fits within each scene, family or physical fixture. Intervals use "
             "20,000 paired bootstrap draws with seed 190920 and are pointwise, conditional on the trained fits. "
             "These splits have been inspected before. Rates are percentages and their differences are percentage points.",
             "", "Greedy deployment takes one path. Stochastic risk averages 16 paths per record. PushT loss gives "
             "equal weight to the last query and the mean over earlier queries. FetchSlide loss is failure probability.",
             "", "The shared policy starts from random weights. Cached sampled gradients use exhaustive pair tables. "
             "Full history exceeds the two-slot budget, recurrent compressors synthesize new representations and "
             "some competitors use additional features. The comparison uses paired evaluation examples. Training cost varies."]
    if report["missing"]:
        lines.extend(["", "Pending primary evaluations include " + ", ".join(report["missing"]) + "."])
    for issue in report["issues"] + report["validation_notes"]:
        lines.extend(["", issue])
    for task, item in report["tasks"].items():
        for length, values in item["panels"].items():
            title = TASKS[task][0] + (f", {length} eligible frames" if length != "all" else "")
            lines.extend(["", f"## {title}", ""])
            if item["preliminary"]:
                lines.extend(["This separate validation split contains the original 96 paired scenes. "
                              "It provides no paired comparison with the held-out scenes.", ""])
            lines.extend([f"{values['units']} independent units, {values['rows']} records per fit.",
                          "", "| Measure | Mean [95% CI] |", "|---|---:|"])
            for key, scores in values["metrics"].items():
                lines.append(f"| {LABELS[key]} | {interval(key, scores)} |")
            for key, comparisons in values["comparisons"].items():
                direction = "higher" if key in RATES else "lower"
                lines.extend(["", f"### {LABELS[key]}, {direction} is better", "",
                              "| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |",
                              "|---|---:|---:|---|"])
                for name, row in comparisons.items():
                    lines.append(f"| {name} | {fmt(key, row['baseline'])} | "
                                 f"{interval(key, row['delta'], True)} | {row['result']} |")
    lines.extend(["", "## Training cost per fit", "", "Counts exclude data preparation, frozen model fitting, "
                  "feature extraction and collecting physical outcomes. Sharing merges identical memory requests "
                  "within a minibatch. These counts do not measure throughput.", "",
                  "| Task | Seed | Device | Decisions | Requests | After sharing | Seconds | Peak MiB |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"])
    for task, item in report["tasks"].items():
        for seed, m in item["fits"].items():
            if task == "gate/both" and seed in report["tasks"][GATE_VALIDATION]["fits"]:
                continue
            peak = "—" if m["peak_bytes"] is None else f"{m['peak_bytes']/2**20:.1f}"
            lines.append(f"| {TASKS[task][0]} | {seed} | {m['machine']} | {m['decisions']:,} | "
                         f"{m['visits']:,} | {m['forecasts']:,} | {m['seconds']:.1f} | {peak} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/unified_retention_20261220"))
    parser.add_argument("--archive", type=Path, default=Path(os.environ.get("PUSHT_ARCHIVE_REPO",
                        f"/scratch/{os.environ.get('USER', '')}/CV_project")))
    parser.add_argument("--strict", action="store_true", help="Fail if any fits or comparison panels are missing.")
    args = parser.parse_args()
    result = summarize(args.root, args.archive)
    for name, body in (("results.md", markdown(result)), ("summary.json", json.dumps(result, indent=2, allow_nan=False)+"\n")):
        target = args.root / name
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(body)
        tmp.replace(target)
        print("Saved", target)
    print("Pending", result["missing"], "Issues", result["issues"])
    if args.strict and not result["complete"]:
        raise SystemExit(1)
