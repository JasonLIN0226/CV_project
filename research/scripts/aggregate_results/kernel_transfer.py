"""Paired video comparisons for the sampled backward actor transferred from FetchSlide."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results import query_shift, unified_retention as base, unified_tuned as prior


ROOT = Path("runs/sampled_value_20261221/transfer")
CELLS = ("gate/both", "motion/stats", "pusht/clean", "pusht/distractors", "gate/validation")
TUNED = "Tuned sampled gradient"
DEFAULT = "Original sampled gradient"
TRANSFER = "Direct transfer"
PRIOR = "Previous policy"
LEARNED = "Frame selector"
RULE = "Rule"
COMPRESS = "Synthetic memory"
UNBOUNDED = "Full-prefix access"
ORACLE = "Privileged reference"
CONTROL = "Input control"
ORDER = (PRIOR, LEARNED, RULE, COMPRESS, UNBOUNDED, CONTROL, ORACLE)


def check_prior(meta, tuned, direct):
    """Verify the warm start and account for both stages without double-counting frozen weights."""
    fields = ("policy", "selection", "epochs", "seconds", "forecasts", "visits",
              "decisions", "parameters", "config")
    initial = meta["prior"]
    base.check(initial == {k: tuned[k] for k in fields}, "Unmatched policy-gradient initialization")
    base.check(initial["epochs"] == 30 and meta["epochs"] == direct["config"]["passes"] == 3,
               "Unexpected number of passes in the two-stage fit")
    fields = ("seed", "actor_seed", "config", "train_units", "budget", "decisions", "visits")
    if meta["env"] != "fetch":
        base.check(meta["sources"]["transfer.md"] == direct["sources"]["protocol.md"] and
                   meta["sources"]["kernel_transfer.py"] == direct["sources"]["kernel_transfer.py"],
                   "Prior and direct fits differ in transfer source")
        fields += ("paths", "ntrain", "selection", "world_sha256")
    for key in fields:
        base.check(meta[key] == direct[key], f"Changed prior and direct settings for {key}")
    # The saved composite state already contains the prior network and one scalar multiplier.
    base.check(meta["parameters"] == initial["parameters"] + direct["parameters"] + 1,
               "Incorrect composite actor size")
    additive = ("epochs", "decisions", "visits", "forecasts", "seconds")
    extra = {k: meta[k] for k in additive}
    total = {k: initial[k]+meta[k] for k in additive}
    extra["parameters"] = meta["parameters"]-initial["parameters"]
    total["parameters"] = meta["parameters"]
    return dict(incremental=extra, total=total)


def load(root, task, seed, lock, shared):
    folder = root / "fits" / task / str(seed)
    meta = base.read(folder / "scores.json")
    _, n, m, siblings = base.TASKS[task]
    identity = (meta["env"] + "/" + meta["variant"], meta["seed"], meta["actor_seed"], meta["budget"],
                meta["ntrain"], meta["neval"], meta["epochs"], meta["paths"], meta["smoke"])
    base.check(identity == (task, seed, base.SEEDS[seed], 2, n, m, lock["config"]["passes"], 16, False),
               f"Incorrect fit settings in {folder}")
    base.check(meta["selection"] == lock["selection"] and meta["config"] == lock["config"],
               f"Incorrect selection in {folder}")
    base.check(("prior" in meta) == (root.name == "prior"), f"Unexpected initialization in {folder}")
    if "development_lock" in lock:
        base.check(meta["development_lock"] == lock["development_lock"] and
                   meta["setting"] == lock["setting"], f"Incorrect development choice in {folder}")
    sources = meta["sources"]
    base.check(sources["protocol.md"] == base.digest(root / "protocol.md"), "Changed protocol")
    for k, h in lock["sources"].items():
        base.check(sources["kernel_protocol.md" if k == "protocol.md" else k] == h, f"Changed {k}")
    for key, h in sources.items():
        base.check(shared.setdefault(key, h) == h, f"Different sources for {key}")
    for key, filename in (("policy", "policy.pt"), ("records", "records.npz")):
        base.check(meta[key] == base.digest(folder / filename), f"Changed {folder / filename}")
    base.check(0 < meta["forecasts"] <= meta["visits"] <= meta["decisions"], "Invalid workload")
    r = base.arrays(folder / "records.npz")
    base.check(all(x.shape[0] == m and np.isfinite(x).all() for x in r.values()), "Invalid evaluation data")
    np.testing.assert_array_equal(r["row"], np.arange(n, n+m))
    counts = np.unique(r["group"], return_counts=True)[1]
    base.check(np.all(counts == siblings), "Incorrect family sizes")
    kept = r["kept"]
    base.check(kept.shape == (m, 2) and np.all((kept[:, 0] >= 0) & (kept[:, 0] < kept[:, 1])
               & (kept[:, 1] < r["steps"] + 2)), "Illegal final memories")
    if task.startswith("gate/"):
        np.testing.assert_allclose(r["risk"], (r["mse_3"]+r["mse_6"])/2, atol=1e-6)
        if task == "gate/both":
            work = Path(os.environ.get("GATE_HOLDOUT", Path.home() / "cv-query-weights-20261220/unified_gate_v1"))
            base.check(meta["holdout"] == base.digest(work / "manifest.json") ==
                       base.read(work / "reference.json")["holdout"], "Gate holdout mismatch")
            np.testing.assert_array_equal(r["steps"], np.repeat([23, 39], 128))
    if task.startswith("pusht/"):
        base.check(meta["visits"] == meta["decisions"], "Missing PushT queries")
        np.testing.assert_allclose(r["terminal"], (r["terminal_6"]+r["terminal_12"])/2, atol=1e-5)
        np.testing.assert_allclose(r["final_loss"], r["terminal"], atol=1e-5)
        r["early"] = 2*r["risk"] - r["terminal"]
    else:
        base.check(meta["visits"] == n*meta["epochs"]*meta["paths"], "Wrong terminal query count")
        np.testing.assert_array_equal(r["risk"], r["final_loss"])
    return meta, r


def prior_refs(task, fits, data, receipt, shared, *, transfer=None):
    refs, tags, costs, work = {}, {}, {}, {}
    for seed, current in data.items():
        old = base.fit(prior.ORIGINAL, task, seed)
        tuned = prior.verified(prior.ROOT, task, seed, receipt, shared)
        costs[str(seed)] = {k: tuned[0][k] for k in ("forecasts", "visits", "decisions", "seconds", "machine")}
        previous_fits = {DEFAULT: old, TUNED: tuned}
        if transfer:
            previous_fits[TRANSFER] = load(transfer["root"], task, seed, transfer["lock"], transfer["sources"])
        if "prior" in fits[str(seed)]:
            work[str(seed)] = check_prior(fits[str(seed)], tuned[0], previous_fits[TRANSFER][0])
        for label, (meta, previous) in previous_fits.items():
            tags[label] = PRIOR
            new = fits[str(seed)]
            for key in ("unified_retention.py", "sampled_risk.py", "unified_"+meta["env"]+".py"):
                base.check(meta["sources"][key] == new["sources"][key], f"Changed adapter or sampler {key}")
            for key in ("row", "group", "steps"):
                np.testing.assert_array_equal(current[key], previous[key])
            # base.fit checks all 30 logged epochs on both historical policy-gradient arms.
            passes = meta["epochs"] if label == TRANSFER else 30
            for key in ("decisions", "visits"):
                base.check(meta[key]*new["epochs"] == new[key]*passes, "Changed path budget per pass")
            for key in prior.MEASURES[meta["env"]]:
                refs.setdefault(key, {}).setdefault(label, []).append(previous[key])
    baseline = {k: {name: np.mean(x, axis=0, dtype=float) for name, x in values.items()} for k, values in refs.items()}
    return baseline, tags, costs, work


def motion(archive, data):
    refs = base.motion_refs(archive, data)
    tags = {k: LEARNED for k in refs["risk"]}
    tags["Full history"] = UNBOUNDED
    runs = archive / "runs"
    anchor = base.arrays(runs / "matched_targets_20261210/motion/motion_seed17.npz")
    controls = base.arrays(runs / "motion_v2_stats_20261208/parts/stats_seed17/exact_risk_losses.npz")
    np.testing.assert_array_equal(controls["episode__check2"], anchor["ids"])
    np.testing.assert_array_equal(controls["pair__check2"], anchor["pairs"])
    for key, name, category in (("salient_rule", "Salience threshold", RULE), ("attention", "Attention", RULE),
                                ("cue_pair", "Annotated cue pair", ORACLE),
                                ("best_pair_after_the_fact", "Hindsight pair", ORACLE)):
        refs["risk"][name] = controls[key+"__check2"].mean(1)
        tags[name] = category
    for filename, field, continuation in (
            ("motion_v2_per_step_20261210/check2.npz", "arms", "learned continuation"),
            ("motion_v2_continuation_20261210/fixed_check2.npz", "objectives", "reservoir continuation")):
        trace = base.arrays(runs / filename)
        for k, expected in (("ids", anchor["ids"]), ("scene_pairs", anchor["pairs"]),
                            (field, ("final_only", "per_step")), ("seeds", tuple(data)),
                            ("cue_pair", anchor["cue"]), ("q", data[17]["steps"]+5)):
            np.testing.assert_array_equal(trace[k], expected)
        idx = np.arange(len(trace["ids"]))
        losses = trace["position_mse"][:, :, idx, trace["q"]].mean((1, 3))
        keep = trace["kept"][:, :, idx, trace["q"]]
        hits = (keep == trace["cue_pair"]).all(-1).mean(1)
        for i, objective in enumerate(("Terminal", "Mixed")):
            if i == 0 and field == "arms":
                np.testing.assert_allclose(losses[0], refs["risk"]["Exact policy gradient"], atol=1e-6)
                continue
            title = f"{objective}, {continuation}"
            refs["risk"][title], refs["cue_pair"][title] = losses[i], hits[i]
            tags[title] = LEARNED
    return refs, tags


def push_names():
    names = {key: label for stage in base.PUSH.values() for key, label in stage.items()}
    names.update(first="First two", spread="First and last", max_distance="Maximum distance",
                 aux_attention="Auxiliary attention",
                 aux_attention_balanced="Auxiliary attention, all queries", space_code="SPACE, code settings",
                 space_short="SPACE, short", space_reservoir="SPACE reservoir control",
                 prediction_surprise="Prediction surprise", temporal_buckets="Temporal buckets",
                 visual_diversity="Visual diversity", hindsight_path="Hindsight path", hindsight_reset="Hindsight pair")
    for init, label in (("terminal", "terminal start"), ("mixed", "mixed start"), ("cold", "random start")):
        if init != "cold":
            names[init+"_B0"] = "Supervision only, "+label
        for obj, suffix in (("mixed", ""), ("terminal", ", final loss")):
            for arm, algorithm in (("DP", "Exact gradient"), ("imitate", "Full-forecast imitation"),
                                   ("sampled", "Cached sampled gradient"), ("CE", "Continued supervision")):
                if (init == "cold" and arm == "CE") or (obj == "terminal" and arm == "sampled"):
                    continue
                names.setdefault(f"{init}_{obj}_{arm}", f"{algorithm}, {label}{suffix}")
    tags = {name: LEARNED for name in names.values()}
    for kind, keys in (
        (RULE, ("uniform", "fifo", "first", "spread", "max_distance", "weaver_sparse", "space_reservoir",
                "prediction_surprise", "temporal_buckets", "visual_diversity")),
        (CONTROL, ("masked", "A0", "A-empty")),
        (COMPRESS, ("pacc_recurrent",)),
        (UNBOUNDED, ("fm_ijepa_published", "fm_dinov2_published", "pacc_full", "full")),
        (ORACLE, ("hindsight_reset", "hindsight_path")),
    ):
        tags.update({names[k]: kind for k in keys})
    base.check(len(tags) == len(names), "PushT display names must be unique")
    return names, tags


def pusht(task, fits, data):
    version = "v5b" if task.endswith("clean") else "v5c"
    reports = Path(os.environ.get("PUSHT_QUERY_RUNS", Path.home() / "cv-query-shift-20261220/runs"))
    work = Path(os.environ.get("PUSHT_WORK_ROOT", Path.home() / "cv-query-weights-20261220"))
    directory = "pusht_query_shift_20261220"
    groups = base.read(Path(os.environ["BM_SCRATCH"]) / "reproduction/acquisition_pusht_20261212" /
                       version / "groups.json")
    names, tags = push_names()
    refs = {}
    for seed, r in data.items():
        info, order, arms = query_shift.cell(reports / directory, version, seed, "balanced")
        base.check(not info["missing"] and not info["incomplete"], f"Missing all-query arms {info}")
        path = work / directory / version / str(seed) / "balanced/reader.pt"
        base.check(info["world"] == base.digest(path), "PushT checkpoint mismatch")
        if fits:
            base.check(fits[str(seed)]["world_sha256"] == info["world"], "PushT transfer model mismatch")
        base.check(groups == order[0], "PushT validation family mismatch")
        np.testing.assert_array_equal(np.unique(groups, return_inverse=True)[1], r["group"])
        np.testing.assert_array_equal(order[1], r["steps"]+5)
        for key, label in names.items():
            for metric, source in (("risk", "mixed"), ("early", "early"), ("terminal", "terminal")):
                refs.setdefault(metric, {}).setdefault(label, []).append(arms[key][source])
    return {k: {name: np.mean(x, axis=0) for name, x in values.items()} for k, values in refs.items()}, tags


def external(task, archive, fits, data):
    if task.startswith("pusht/"):
        return pusht(task, fits, data)
    if task == "motion/stats":
        return motion(archive, data)
    issues = []
    refs = base.gate_refs(prior.ORIGINAL, task, data, fits, issues)
    base.check(not issues, str(issues))
    return refs, {"Local deletion labels": LEARNED, "Future similarity": LEARNED, "Full history": UNBOUNDED,
                  "Recent frames only": CONTROL, "Recurrent compression, all 10 starts": COMPRESS}


def preflight(archive):
    """Verify baseline identity and row order on prior records without creating a transfer report."""
    receipt, sources = prior.lock(prior.ROOT, prior.ORIGINAL), {}
    for task in CELLS:
        fits, data = {}, {}
        for seed in base.SEEDS:
            fits[str(seed)], data[seed] = prior.verified(prior.ROOT, task, seed, receipt, sources)
        refs, tags = external(task, archive, {} if task.startswith("pusht/") else fits, data)
        base.check(set(refs["risk"]) == set(tags), "Unlabeled comparators")
        for label, row in refs["risk"].items():
            base.check(row.shape == data[17]["risk"].shape and np.isfinite(row).all(), label)
        print("Verified", task, len(tags), "comparators", flush=True)


def diagnostics(data, mask):
    rows = {key: np.concatenate([v[key][mask] for v in data.values()]) for key in data[17]}
    scores = {}
    for key, outcome in (("cue_kept", "route_accuracy"), ("cue_pair", "risk")):
        if key in rows:
            for kept in (True, False):
                idx = rows[key] == kept
                scores["kept" if kept else "missed"] = dict(
                    metric=outcome, count=int(idx.sum()), mean=float(rows[outcome][idx].mean()) if idx.any() else None)
    return scores


def verify_physical_actor(actor, data, saved):
    """Replay irreversible writes without the training sampler or saved memory indices."""
    import torch
    with torch.no_grad():
        for rows in data.eval_ids.split(64):
            idx = (rows - data.eval_ids[0]).numpy()
            kept = torch.arange(2).expand(len(rows), -1)
            for t in range(14):
                clock = torch.full_like(rows, t)
                pool = torch.cat((kept, (clock+2)[:, None]), 1)
                logits = actor(data.features(rows, clock, pool), clock, pool)
                drop = logits.argmax(1, keepdim=True)
                kept = pool[torch.arange(3) != drop].reshape(-1, 2)
            outcome = data.metrics(rows, clock, kept)
            for key, value in dict(row=rows, kept=kept, group=data.groups[rows], **outcome).items():
                np.testing.assert_array_equal(value.numpy(), saved[key][idx])


def physical(root, archive):
    """Check the three new robot fits against the same three archived actor seeds."""
    if root.name not in ("prior", "refinement"):
        return None
    if root.name == "refinement" and base.read(root/"selection.json")["setting"] == "incoming":
        return None
    folder = root/"physical"
    if not all((folder/"fits/kernel"/str(s)/"scores.json").is_file() for s in base.SEEDS):
        return None
    import torch
    from scripts.aggregate_results import sampled_value_fetch as fetch, verify_backward
    from scripts.train_scorer import kernel_transfer as kt, unified_fetch
    from scripts.train_scorer import kernel_prior as kp, kernel_refinement as kr

    direct_root = root.parent/"kernel"
    lock = base.read(direct_root/"selection.json")
    receipt = prior.lock(prior.ROOT, prior.ORIGINAL)
    env = unified_fetch.load("pickup", 17, torch.device("cpu"))
    fits, work, outputs, other, shared = {}, {}, {}, {TUNED: [], TRANSFER: []}, {}
    costs = {}
    for seed in base.SEEDS:
        tuned, old = prior.verified(prior.ROOT, "fetch/pickup", seed, receipt, shared)
        direct, raw = fetch.load_fit(direct_root, "kernel", seed)
        direct_actor, _ = verify_backward.load_actor(direct_root, seed, env)
        verify_physical_actor(direct_actor, env, raw)
        meta, saved = fetch.load_fit(folder, "kernel", seed)
        base.check((meta["env"], meta["variant"], meta["ntrain"], meta["neval"], meta["epochs"],
                    meta["budget"], meta["paths"], meta["actor_seed"]) ==
                   ("fetch", "pickup", 2304, 8192, 3, 2, 16, base.SEEDS[seed]), "Wrong physical fit")
        base.check(meta["config"] == lock["config"] and
                   meta["selection"] == base.digest(direct_root/"selection.json") and
                   meta["sources"]["protocol.md"] == base.digest(root/"protocol.md") and
                   meta["sources"]["transfer.md"] == base.digest(root.parent/"transfer/protocol.md"),
                   "Changed FetchSlide protocol or kernel configuration")
        for key, sha in lock["sources"].items():
            base.check(meta["sources"]["kernel_protocol.md" if key == "protocol.md" else key] == sha,
                       f"Changed physical actor input {key}")
        for key in ("train_units", "decisions", "visits", "input_dim", "feature_dim"):
            base.check(meta[key] == direct[key], f"Unmatched physical {key}")
        state = torch.load(folder/"fits/kernel"/str(seed)/"policy.pt", map_location="cpu", weights_only=True)
        if root.name == "prior":
            work[str(seed)] = check_prior(meta, tuned, direct)
            actor, _ = kp.load_prior("fetch/pickup", seed, env, meta["config"])
            for key, value in actor.state_dict().items():
                if key.startswith("prior.") or key == "enc.landmarks":
                    base.check(torch.equal(value, state[key]), f"Changed initial actor or landmark {key}")
            actor.load_state_dict(state, strict=True)
            base.check(float(actor.coefficient) == .125, "Unexpected initial policy coefficient")
        else:
            selection = root/"selection.json"
            base.check(meta["setting"] == base.read(selection)["setting"] and
                       meta["development_lock"] == base.digest(selection), "Unmatched physical refinement")
            points = kr.landmarks(env, env.train_ids, base.SEEDS[seed])
            base.check(torch.equal(state["encoder.landmarks"], points), "Changed physical landmarks")
            actor = kt.reconstruct(state, meta)
        base.check(sum(t.numel() for t in actor.state_dict().values()) == meta["parameters"],
                   "Incorrect static physical actor size")
        verify_physical_actor(actor.eval(), env, saved)
        for key in ("row", "group", "steps"):
            np.testing.assert_array_equal(saved[key], raw[key])
            np.testing.assert_array_equal(saved[key], old[key])
        fits[str(seed)] = meta
        costs[str(seed)] = {k: tuned[k] for k in ("forecasts", "visits", "decisions", "seconds", "machine")}
        outputs[seed] = saved
        other[TUNED].append(old["success"])
        other[TRANSFER].append(raw["success"])
        print("Replayed FetchSlide", root.name, seed, len(saved["row"]), flush=True)
    refs = base.fetch_refs(archive, outputs)
    refs["success"].update({k: np.mean(v, axis=0, dtype=float) for k, v in other.items()})
    values = base.panel(outputs, np.ones(len(outputs[17]["row"]), bool), refs)
    return dict(fits=fits, work=work, panel=values, prior_work=costs)


def physical_rows(item):
    values = item["panel"]
    scores = values["metrics"]["success"]
    lines = ["", "## Modified FetchSlide", "",
             f"Greedy success was **{base.interval('success', scores)}%**. Each of the three new actors "
             "and the three direct fits reproduced every retained pair, command, role indicator and outcome "
             "from the probe stream on 8,192 inventories. This check reuses recorded outcomes. The paired "
             "95% intervals resample 64 physical setups, preserving the 128 inventories per setup and three fits.",
             "", "| Comparator | Success (%) | Actor minus comparator (pp) [95% CI] | Result |",
             "|---|---:|---:|---|"]
    for label in (TRANSFER, TUNED, "Neural imitation, supervised start", "Fitted future regret",
                  "Arrival model", "Peak rule", "Full history"):
        row = values["comparisons"]["success"][label]
        lines.append(f"| {label} | {base.fmt('success', row['baseline'])} | "
                     f"{base.interval('success', row['delta'], True)} | {row['result']} |")
    return lines


def summarize(root, archive):
    lock = base.read(root.parent / "kernel/selection.json")
    lock["selection"] = base.digest(root.parent / "kernel/selection.json")
    receipt = prior.lock(prior.ROOT, prior.ORIGINAL)
    shared, old_sources = {}, {}
    report = dict(bootstrap_seed=base.BOOT, draws=base.DRAWS, config=lock["config"],
                  selection=lock["selection"], protocol=base.digest(root / "protocol.md"),
                  missing=[], tasks={})
    transfer = None
    if root.name == "prior":
        report["initialization"] = "tuned"
        transfer = dict(root=root.parent / "transfer", lock=lock.copy(), sources={})
    elif root.name == "refinement":
        choice = root / "selection.json"
        selection = base.read(choice)
        for path, digest in selection["hashes"].items():
            base.check(base.digest(root/path) == digest, "Changed development scores")
        report["setting"] = selection["setting"]
        report["development_lock"] = base.digest(choice)
        if report["setting"] == "incoming":
            # The selected configuration is exactly the original transfer, with no duplicate fitting.
            root = root.parent / "transfer"
        else:
            transfer = dict(root=root.parent / "transfer", lock=lock.copy(), sources={})
            lock["setting"] = report["setting"]
            lock["development_lock"] = report["development_lock"]
    for task in CELLS:
        data = {}
        item = report["tasks"][task] = dict(fits={}, panels={})
        for seed in base.SEEDS:
            if not (root / "fits" / task / str(seed) / "scores.json").exists():
                report["missing"].append(f"{task}/{seed}")
                continue
            meta, r = load(root, task, seed, lock, shared)
            if data:
                for key in ("row", "group", "steps"):
                    np.testing.assert_array_equal(next(iter(data.values()))[key], r[key])
            item["fits"][str(seed)] = meta
            data[seed] = r
        if len(data) != len(base.SEEDS):
            continue
        refs, tags, item["prior_work"], work = prior_refs(
            task, item["fits"], data, receipt, old_sources, transfer=transfer)
        if work:
            item["work"] = work
        other, labels = external(task, archive, item["fits"], data)
        tags.update(labels)
        for key, rows in other.items():
            refs.setdefault(key, {}).update(rows)
        base.check(set(refs["risk"]) == set(tags), "Unlabeled comparators")
        item["categories"] = tags
        steps = data[17]["steps"]
        lengths = (25, 41) if task == "gate/both" else (25,) if task == base.GATE_VALIDATION else (None,)
        for length in lengths:
            mask = steps == length-2 if length else np.ones(len(steps), bool)
            values = base.panel(data, mask, refs)
            values["diagnostics"] = diagnostics(data, mask)
            item["panels"][str(length or "all")] = values
        print("Compared", task, len(tags), "methods", flush=True)
    test = report["tasks"]["gate/both"]["fits"]
    validation = report["tasks"][base.GATE_VALIDATION]["fits"]
    for seed in test.keys() & validation.keys():
        base.check(test[seed]["policy"] == validation[seed]["policy"] and
                   test[seed]["validation_records"] == validation[seed]["records"], "Gate replays differ")
    report["complete"] = not report["missing"]
    if transfer:
        report["physical"] = physical(root, archive)
    return report


def markdown(report):
    summary = ("The [transfer protocol](protocol.md) fixes the three passes and greedy deployment."
               if "setting" not in report else
               f"The [development selection](selection.json) chose **{report['setting']}** under the "
               "[refinement protocol](protocol.md). The [original transfer](../transfer/results.md) remains "
               "the primary comparison. The refinement is exploratory.")
    title = "Sampled backward actor-critic on the three video tasks"
    robot = "../kernel/results.md"
    if report.get("initialization") == "tuned":
        title = "Sampled backward actor-critic initialized from a learned selector"
        robot = "physical/results.md"
        summary = ("This [exploratory comparison](protocol.md) starts from the [tuned policy gradient]"
                   "(../../unified_tuning_20261220/results.md) and adds three backward passes. At deployment "
                   "the actor adds one eighth of the frozen network logits to the fitted residual logits. "
                   "The [direct transfer](../transfer/results.md) starts with uniform logits. "
                   "The comparison with initialization combines extra compute and a different update. "
                   "It cannot identify the effect of the update at equal cost.")
    if report.get("physical"):
        robot = "physical/results.md"
    lines = [f"# {title}", "",
             "Each fit uses the [FetchSlide configuration](../kernel/selection.json) and a frozen world model. "
             f"{summary} "
             f"The weights are trained separately. See [modified FetchSlide]({robot}) for robot outcomes.",
             "", "Each difference subtracts the comparator from the actor on the same evaluation examples. "
             "We average siblings and fixed seeds within each independent scene or family and resample these units "
             "jointly 20,000 times with seed 190920. Rates are percentages and their changes are percentage points. "
             "Only pointwise 95% intervals that exclude zero support an advantage or disadvantage. These splits "
             "have been inspected previously. Intervals omit selection, seed uncertainty and multiplicity.",
             "", "The main measure is greedy MSE. Cued turn also reports route accuracy. PushT weights the last "
             "query and the mean of earlier queries equally. Stochastic loss averages 16 sampled paths. "
             "The two Gate test lengths share the same fitted checkpoints. Validation uses different scenes.",
             "", "Comparisons hold evaluation examples fixed. Training costs, initializations and features can differ. "
             "Synthetic memory uses learned tokens and full-prefix methods access extra history. "
             "A separately trained empty archive changes the predictor. Privileged references can use annotations or "
             "realized outcomes. Supervised start in PushT means terminal supervision unless mixed is specified."]
    if report["missing"]:
        lines += ["", "Pending fits include " + ", ".join(report["missing"]) + "."]
    lines += ["", "## At a glance", "",
              "The best observed learned frame selector is selected separately for each row from the listed "
              "learned policies, including earlier methods from this project. Its interval is descriptive. "
              "The detailed tables also include simple rules, compression and extra-history controls.",
              "", "| Task | Metric | Actor | Best learned selector | Score | Actor minus selector [95% CI] |",
              "|---|---|---:|---|---:|---:|"]
    for task, item in report["tasks"].items():
        if task == base.GATE_VALIDATION:
            continue
        for length, values in item["panels"].items():
            title = base.TASKS[task][0] + (f", {length} frames" if length != "all" else "")
            for key in (("risk", "route_accuracy") if task == "gate/both" else ("risk",)):
                sign = -1 if key in base.RATES else 1
                rivals = values["comparisons"][key]
                candidates = [k for k in rivals if item["categories"][k] in (LEARNED, PRIOR)]
                label = min(candidates, key=lambda name: sign*rivals[name]["baseline"])
                row = rivals[label]
                actor = base.fmt(key, values["metrics"][key]["mean"])
                lines.append(f"| {title} | {base.LABELS[key]} | {actor} | {label} | "
                             f"{base.fmt(key, row['baseline'])} | {base.interval(key, row['delta'], True)} |")
    for task, item in report["tasks"].items():
        for length, values in item["panels"].items():
            title = base.TASKS[task][0] + (f", {length} eligible frames" if length != "all" else "")
            lines += ["", "## " + title, "", f"{values['units']} independent units and {values['rows']} videos per fit.",
                      "", "| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |",
                      "|---|---:|---:|---:|---:|"]
            for metric, scores in values["metrics"].items():
                cells = " | ".join(base.fmt(metric, scores["by_seed"][str(seed)]) for seed in base.SEEDS)
                lines.append(f"| {base.LABELS[metric]} | {base.interval(metric, scores)} | {cells} |")
            if values["diagnostics"]:
                lines += ["", "Descriptive outcome by retained cue status across video–seed combinations. "
                          "These subsets can differ in difficulty.", ""]
                for label, score in values["diagnostics"].items():
                    value = base.fmt(score["metric"], score["mean"]) if score["count"] else "—"
                    lines.append(f"- Cue {label} ({score['count']:,} combinations), "
                                 f"{base.LABELS[score['metric']].lower()} {value}.")
            for key in ("risk", "route_accuracy", "cue_kept", "cue_pair", "early", "terminal"):
                comparisons = values["comparisons"].get(key, {})
                if not comparisons:
                    continue
                direction = "higher" if key in base.RATES else "lower"
                lines += ["", f"### {base.LABELS[key]}, {direction} is better", "",
                          "| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |",
                          "|---|---|---:|---:|---|"]
                sign = -1 if key in base.RATES else 1
                def sort(name):
                    return ORDER.index(item["categories"][name]), sign*comparisons[name]["baseline"]
                for name in sorted(comparisons, key=sort):
                    row = comparisons[name]
                    lines.append(f"| {item['categories'][name]} | {name} | {base.fmt(key, row['baseline'])} | "
                                 f"{base.interval(key, row['delta'], True)} | {row['result']} |")
    if report.get("physical"):
        lines += physical_rows(report["physical"])
    if report.get("initialization") == "tuned":
        return "\n".join(lines+prior_work(report))+"\n"
    lines += ["", "## Training work", "",
              "Gate holdout reuses the validation weights. Requests count visited memories at scored queries. "
              "Forecasts merge identical requests within a pass. The motion adapter uses three frozen world "
              "models per memory. The tuned sampled gradient uses 30 passes and the same 16 paths per pass. "
              "The ratio divides actor forecasts by tuned forecasts. These counts exclude development runs. "
              "Elapsed fit time excludes data loading and evaluation. Hardware and throughput differ.",
              "", "| Task | Seed | Decisions | Requests | Forecasts | Tuned forecasts | Ratio | Seconds | Peak RSS (MiB) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task, item in work_items(report):
        if task == "gate/both":
            continue
        for seed, row in item["fits"].items():
            prior_n = item.get("prior_work", {}).get(seed, {}).get("forecasts")
            ratio = f"{prior_n:,} | {row['forecasts']/prior_n:.1%}" if prior_n else "— | —"
            lines.append(f"| {base.TASKS[task][0]} | {seed} | {row['decisions']:,} | {row['visits']:,} | "
                         f"{row['forecasts']:,} | {ratio} | {row['seconds']:.1f} | {row['peak_rss_kb']/1024:.1f} |")
    return "\n".join(lines)+"\n"


def work_items(report):
    yield from report["tasks"].items()
    if report.get("physical"):
        yield "fetch/pickup", report["physical"]


def prior_work(report):
    lines = ["", "## Training work including initialization", "",
             "Each total includes 30 sampled policy-gradient passes plus three backward passes, each with "
             "16 paths per episode. Each cell lists the incremental work of those three passes followed "
             "by the total over 33 passes. The forecast count merges repeated requests within a batch "
             "or pass. The motion adapter runs three world models per memory. Times add separately "
             "recorded fit times and exclude development runs, data preparation and evaluation. "
             "Hardware can differ. Static scalar counts include feature buffers, the fitted actor and "
             "its frozen initial network. Gate holdout uses the validation weights without retraining.",
             "", "| Task | Seed | Decisions (extra / total) | Requests (extra / total) | Forecasts (extra / total) "
             "| Seconds (extra / total) | Static scalars (extra / total) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for task, item in work_items(report):
        if task == "gate/both":
            continue
        for seed, row in item.get("work", {}).items():
            cells = []
            for key in ("decisions", "visits", "forecasts", "seconds", "parameters"):
                spec = ",.1f" if key == "seconds" else ","
                cells.append(f"{row['incremental'][key]:{spec}} / {row['total'][key]:{spec}}")
            lines.append(f"| {base.TASKS[task][0]} | {seed} | " + " | ".join(cells) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=Path(os.environ.get("PUSHT_ARCHIVE_REPO",
                        f"/scratch/{os.environ.get('USER', '')}/CV_project")))
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--check-controls", action="store_true")
    parser.add_argument("--check-physical", action="store_true", help="Verify only the follow-up robot actors")
    args = parser.parse_args()
    if args.check_controls:
        preflight(args.archive)
        return
    if args.check_physical:
        item = physical(args.root, args.archive)
        base.check(item is not None, "Need all three new physical fits in prior or refinement")
        print("\n".join(physical_rows(item)))
        if item["work"]:
            print("\n".join(prior_work(dict(physical=item, tasks={}))))
        return
    report = summarize(args.root, args.archive)
    for name, body in (("summary.json", json.dumps(report, indent=2, allow_nan=False)+"\n"),
                       ("results.md", markdown(report))):
        target = args.root / name
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(body)
        tmp.replace(target)
        print("Saved", target)
    if report["missing"]:
        print("Missing", report["missing"])
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
