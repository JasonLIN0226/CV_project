"""Paired, family-level PushT forecast report for the query-time control."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


VERSIONS = {"v5c": "Distractors", "v5b": "Clean"}
SEEDS = {17: 113, 29: 127, 43: 149}
CONDITIONS = ("final", "balanced", "uniform", "exposure", "allpca", "replica")
FOCUS = "terminal_mixed_DP"
FIRST = 6
BOOTSTRAP = 65433
DRAWS = 20000
METRICS = ("early", "terminal", "mixed", "equal_query")
EXTRAS = ("fm_ijepa_online", "fm_dinov2_online", "pacc_recurrent",
          "fm_ijepa_published", "fm_dinov2_published", "pacc_full")
SPACE = {"space_paper", "space_code", "space_short", "space_held", "space_reservoir",
         "weaver_sparse", "prediction_surprise", "temporal_buckets", "visual_diversity"}


def stages(condition):
    """Stage names and their minimally required method keys."""
    expected = {"world": set(), "controls": {"full", "fifo", "first", "spread", "uniform",
                                               "full_swap", "A0", "A-empty", "masked", "archived_DP"}}
    if condition == 'replica':
        return expected
    primary = condition in ("final", "balanced")
    for start in (("terminal", "mixed", "cold") if primary else ("terminal",)):
        keys = set() if start == "cold" else {start+"_B0"}
        for objective in ("mixed", "terminal"):
            prefix = f"{start}_{objective}_"
            keys.update([prefix+"DP", prefix+"imitate"])
            if start != "cold":
                keys.add(prefix+"CE")
            if objective == "mixed":
                keys.add(prefix+"sampled")
        expected["learned_"+start] = keys
    if primary:
        expected["space"] = SPACE
        pafu = {"pafu_write", "pafu_rescore", "aux_attention"}
        if condition == "balanced":
            pafu = pafu | {k+"_balanced" for k in pafu}
        expected["extra_pafu"] = pafu
        expected.update({"extra_"+key: {key} for key in EXTRAS})
    return expected


def metrics(row, q):
    """Weight each episode equally irrespective of the number of eligible queries."""
    values = {}
    for suffix in ("", "_6", "_12"):
        keys = ["early"+suffix, "terminal"+suffix]
        if suffix and not any(k in row for k in keys):
            continue
        early, last = [np.asarray(row[k], dtype=np.float64) for k in keys]
        if any(v.shape != (96,) or not np.isfinite(v).all() or v.min() < 0 for v in (early, last)):
            raise ValueError("Expected 96 finite nonnegative episode losses")
        values.update(zip((m+suffix for m in METRICS),
                          (early, last, (early+last)/2, (early*(q-FIRST)+last)/(q-FIRST+1))))
    if "mixed" in row:
        np.testing.assert_allclose(values["mixed"], row["mixed"], rtol=1e-5, atol=1e-6)
    if "early_6" in values or "early_12" in values:
        for m in ("early", "terminal"):
            np.testing.assert_allclose(values[m], (values[m+"_6"]+values[m+"_12"])/2,
                                       rtol=1e-5, atol=6e-5)
    return values


def check_learned(payload):
    """Starts and compute must match within the selector training comparisons."""
    fit = payload["meta"]["fit"]
    arms = fit["arms"]
    if arms.keys() != payload["methods"].keys() or fit["observed"]["pairs"] != fit["imitation"]["pairs"]:
        raise ValueError("Different deployment arms or training pair counts")
    if fit["observed"]["queries"] != fit["imitation"]["full_reference_calls"]:
        raise ValueError("Different training queries")
    for name, item in arms.items():
        if name.endswith("_B0"):
            continue
        start, target, method = name.split("_")
        dp = arms[f"{start}_{target}_DP"]
        if (item["initial_sha256"] != dp["initial_sha256"] or
                (start != "cold" and item["initial_sha256"] != arms[start+"_B0"]["sha256"])):
            raise ValueError("Different selector starts")
        if method == "CE":
            if (item["pool_sha256"] != arms[start+"_B0"]["pool_sha256"] or
                    2*abs(item["actual_mac"]-dp["actual_mac"]) > item["pool_mac"]):
                raise ValueError("Different supervised pools or unmatched linear MACs")
        elif item["updates"] != 1350 or item["actual_mac"] != dp["actual_mac"]:
            raise ValueError("Different policy training budgets")


def cell(root, version, seed, condition):
    folder = root / version / str(seed) / condition
    expected = stages(condition)
    optional = {"cross", "space", "bounds"} - set(expected)
    info = dict(version=version, seed=seed, condition=condition, expected=list(expected),
                received=[], missing=[], jobs={}, optional=[], incomplete=[])
    raw = {}
    order = None
    world = None
    for stage in [*expected, *sorted(optional)]:
        path = folder / (stage+".json")
        if not path.is_file():
            if stage in expected:
                info["missing"].append(stage)
            continue
        item = json.loads(path.read_text())
        info["jobs"][stage] = item.get("job")
        if stage == "world":
            if (item["version"], item["seed"], item["condition"]) != (version, seed, condition):
                raise ValueError(f"World model identity mismatch in {path}")
            if item["predictions_per_epoch"] != 2880:
                raise ValueError(f"Different training split at {path}")
            if condition != "final":
                for mode in ("recent", "full", "empty"):
                    fit = item[mode]
                    if fit["updates"] != 2700 or fit["predictions"] != 172800:
                        raise ValueError(f"Different world model training budget at {path}")
                    if condition != "uniform" and not np.isclose(fit["final_weight"], 1. if condition=="replica" else .5):
                        raise ValueError(f"Incorrect final-query weight at {path}")
            world = item["sha256"]
            info["world"] = world
            info["received"].append(stage)
            continue
        identity = (item["version"], item["seed"], item["actor"], item["condition"], item["stage"])
        if identity != (version, seed, SEEDS[seed], condition, stage):
            raise ValueError(f"Stage identity mismatch in {path}")
        if world is None:
            info["incomplete"].append(stage+" (world receipt missing)")
            continue
        if item["world"] != world:
            raise ValueError(f"Different frozen world models at {path}")
        methods = item["methods"]
        missing = expected.get(stage, set())-methods.keys()
        if missing or not methods:
            info["incomplete"].append(stage+" (missing methods "+", ".join(sorted(missing))+")")
            continue
        if stage.startswith("learned_"):
            check_learned(item)
            if condition=="balanced":
                ref = folder.parent/'final'/(stage+'.json')
                if ref.is_file():
                    prior = json.loads(ref.read_text())['meta']['fit']
                    actual = item['meta']['fit']
                    for k in ('device','torch','actor','train','clocks','basis','code'):
                        if prior['signature'][k] != actual['signature'][k]:
                            raise ValueError(f'Unmatched {k} in paired selector runs {path}')
                    if prior['order_sha256'] != actual['order_sha256']:
                        raise ValueError(f'Unmatched minibatch order in {path}')
                    if stage=='learned_cold' and any(prior['arms'][k]['initial_sha256']!=entry['initial_sha256']
                                for k,entry in actual['arms'].items()):
                        raise ValueError(f'Unmatched random initialization in {path}')
        if stage == "controls":
            order = (item["meta"]["groups"], item["meta"]["q"])
        if methods.keys() & raw.keys():
            raise ValueError(f"Duplicate method names in {path}")
        raw.update(methods)
        info["received" if stage in expected else "optional"].append(stage)
    if order is None:
        return info, None, {}
    groups, clocks = order
    q = np.asarray(clocks)
    if len(groups) != 96 or q.shape != (96,) or q.min() <= FIRST or q.dtype.kind not in "iu":
        raise ValueError(f"Bad query or family metadata in {folder}")
    data = {k: metrics(row, q) for k, row in raw.items()}
    for k in ("full", FOCUS):
        if k in data and "mixed_6" not in data[k]:
            info["incomplete"].append(k+" (missing individual horizons)")
    return info, order, data


def bootstrap_weights():
    draws = np.random.default_rng(BOOTSTRAP).integers(0, 32, size=(DRAWS, 32))
    counts = np.zeros((DRAWS, 32), dtype=np.float64)
    np.add.at(counts, (np.arange(DRAWS)[:, None], draws), 1.)
    return counts/32


def estimate(terms, weights):
    """Compute signed sums within the same seed and family before resampling."""
    seeds = sorted(set.intersection(*(set(arm) for _, arm in terms)))
    if not seeds:
        return None
    keys = sorted(set.intersection(*(set(arm[s]) for _, arm in terms for s in seeds)))
    # Each input value is a vector of 32 physical-family averages.
    x = np.stack([[sum(c*arm[s][k] for c, arm in terms) for k in keys] for s in seeds])
    means = x.mean(0)
    ci = np.percentile(np.einsum("ij,kj->ik", weights, means), [2.5, 97.5], axis=0)
    return dict(seeds=seeds, complete=seeds == list(SEEDS),
                metrics={k: dict(mean=float(means[i].mean()), lo=float(ci[0, i]), hi=float(ci[1, i]),
                                 by_seed={str(s): float(x[j, i].mean()) for j, s in enumerate(seeds)})
                         for i, k in enumerate(keys)})


def summarize(out, version, weights, coverage):
    grid = {c: defaultdict(dict) for c in CONDITIONS}
    reference = None
    for c in CONDITIONS:
        for s in SEEDS:
            info, order, data = cell(out, version, s, c)
            coverage.append(info)
            if not data:
                continue
            if reference is None:
                reference = order
                groups = np.asarray(order[0])
                ids = np.stack([np.flatnonzero(groups == key) for key in sorted(set(order[0]))])
                if ids.shape != (32, 3):
                    raise ValueError("Expected 32 families of three siblings")
            elif reference != order:
                raise ValueError(f"Misaligned families or query times {version} {s} {c}")
            for arm, cols in data.items():
                grid[c][arm][s] = {k: x[ids].mean(1) for k, x in cols.items()}

    def compare(*parts):
        return estimate([(sign, grid[c].get(k, {})) for sign, c, k in parts], weights)

    panels = {}
    for c, arms in grid.items():
        panel = dict(arms={}, focus_minus={}, matched={})
        for key in sorted(arms):
            panel["arms"][key] = compare((1, c, key))
            if key != FOCUS:
                contrast = compare((1, c, FOCUS), (-1, c, key))
                if contrast:
                    panel["focus_minus"][key] = contrast
            if key.endswith("_DP") and not key.endswith("_fixed_DP"):
                for suffix in ("imitate", "CE", "sampled"):
                    other = key[:-2]+suffix
                    delta = compare((1, c, key), (-1, c, other))
                    if delta:
                        panel["matched"][key+" minus "+other] = delta
        for arm in ("archived_DP", "hindsight_path", "hindsight_reset", "masked_early_full_final", "masked", "full_swap", "A-empty", "final_fixed_DP", "balanced_fixed_DP"):
            delta = compare((1,c,arm),(-1,c,"full"))
            if delta:
                panel["matched"][arm+" minus full"] = delta
        panels[c] = panel
    changes = {}
    for c, ref in (("balanced", "final"), ("uniform", "balanced"),
                   ("exposure", "balanced"), ("allpca", "balanced"), ("replica", "final"), ("balanced", "replica")):
        contrasts = {"gap": compare((1, c, FOCUS), (-1, c, "full"), (-1, ref, FOCUS), (1, ref, "full"))}
        contrasts["archived_gap"] = compare((1,c,"archived_DP"),(-1,c,"full"),(-1,ref,"archived_DP"),(1,ref,"full"))
        for arm in sorted(grid[c].keys() & grid[ref].keys()):
            contrasts[arm] = compare((1, c, arm), (-1, ref, arm))
        changes[c+"_minus_"+ref] = {k: v for k, v in contrasts.items() if v}
    return dict(conditions=panels, changes=changes)


def fmt(result, metric="mixed", interval=True):
    if not result or metric not in result["metrics"]:
        return "—"
    m = result["metrics"][metric]
    if interval:
        return f"{m['mean']:+.5f} [{m['lo']:+.5f}, {m['hi']:+.5f}]"
    return f"{m['mean']:.5f}"


def seed_ids(result):
    return ", ".join(map(str, result["seeds"])) if result else "—"


def timing_by_stage(out, weights):
    """Change one world-model training schedule while reusing identical decisions."""
    result = {}
    cells = ("replica_replica", "replica_balanced", "balanced_replica", "balanced_balanced")
    for version in VERSIONS:
        scores = {k: {"archived_DP": {}, "full": {}} for k in cells}
        for seed in SEEDS:
            obj = json.loads((out/"stages"/f"{version}-{seed}.json").read_text())
            if (obj["version"], obj["seed"]) != (version, seed) or set(obj["cells"]) != set(cells):
                raise ValueError("Stage crossing mismatch")
            groups = np.asarray(obj["groups"])
            ids = np.stack([np.flatnonzero(groups == key) for key in sorted(set(groups))])
            if ids.shape != (32, 3):
                raise ValueError("Unexpected sibling groups")
            for k, cell_data in obj["cells"].items():
                base, history = k.split("_")
                control = json.loads((out/version/str(seed)/base/"controls.json").read_text())
                if (cell_data["recent_source"] != control["world"] or
                        obj["selector"] != control["meta"]["archived_selector"] or
                        obj["q"] != control["meta"]["q"] or obj["groups"] != control["meta"]["groups"]):
                    raise ValueError("Different stage inputs")
                if base != history and not np.isclose(cell_data["training"]["final_weight"],
                                                       .5 if history == "balanced" else 1.):
                    raise ValueError("Different adapter training schedule")
                for method in scores[k]:
                    m = metrics(cell_data["scores"][method], np.asarray(obj["q"]))
                    scores[k][method][seed] = {key: values[ids].mean(1) for key, values in m.items()}

        def contrast(signs):
            return estimate([(sign*factor, scores[cell][method])
                             for cell, sign in zip(cells, signs) if sign
                             for method, factor in (("archived_DP", 1), ("full", -1))], weights)

        rows = {k: dict(full=estimate([(1, scores[k]["full"])], weights),
                        fixed=estimate([(1, scores[k]["archived_DP"])], weights),
                        gap=contrast(np.eye(4)[i])) for i, k in enumerate(cells)}
        effects = {label: contrast(signs) for label, signs in (
            ("History timing, recent final", (-1, 1, 0, 0)),
            ("History timing, recent all", (0, 0, -1, 1)),
            ("Recent timing, history final", (-1, 0, 1, 0)),
            ("Recent timing, history all", (0, -1, 0, 1)),
            ("Interaction", (1, -1, -1, 1)))}
        result[version] = dict(rows=rows, effects=effects)
    return result


def render(summary):
    title = "Complete panel" if summary["complete"] else "Partial panel"
    c = summary["coverage"]
    lines = ["# PushT query-time control", "",
             f"**{title}** · {c['received']} of {c['required']} required stages verified. "
             f"Fixed-selector cross-evaluations available in {c['cross_received']} of 12 primary cells.",
             "", "[Protocol](protocol.md) · [Per-seed results and paired intervals](summary.json)", "",
             "The primary comparison is the terminal-supervised selector refined by mixed observed-future "
             "DP versus the full prefix on distractors. Lower forecast MSE is better. Negative DP − full "
             "values favor retaining two frames. A positive change in this gap means the advantage shrank "
             "or the disadvantage grew after training the world model at all query times.", "",
             "We average +6 and +12 errors in the original standardized visual space. Mixed weights the "
             "early mean and final query equally. Equal-query gives every query in an episode equal weight. "
             "Seed IDs denote world model seeds 17, 29 and 43 paired with selector seeds 113, 127 and 149. "
             "Each contrast uses only its common seeds. Intervals use 20,000 paired resamples of 32 families, "
             "after averaging three siblings and the listed fits per family. They are marginal 95% intervals "
             "conditional on the fitted models. The data are reused development episodes.", ""]
    if not summary["complete"]:
        lines.extend(["**Interim results.** Missing stages are listed below. Rows with different seed sets "
                      "are not directly comparable. A dash denotes an unavailable comparison.", ""])
    lines.extend(["## Does the full-prefix comparison change?", "",
                  "| Rendering | World model training | Seeds | Early DP − full | Final DP − full | Mixed DP − full | Equal-query DP − full |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for version, data in summary["data"].items():
        panels = data["conditions"]
        main = [(k, panels[k]["focus_minus"].get("full")) for k in ("final", "balanced")]
        main.append(("Balanced − final", data["changes"]["balanced_minus_final"].get("gap")))
        for name, result in main:
            lines.append("| "+" | ".join([VERSIONS[version], name, seed_ids(result)] +
                                         [fmt(result, k) for k in METRICS])+" |")
    lines.extend(["", "### Can two frames match the full prefix, even with hindsight?", "",
                  "These paired gaps subtract full-prefix MSE from each two-frame method. "
                  "The path oracle sees the future but obeys irreversible deletion. The reset oracle can recover any old pair at each query. "
                  "A positive reset gap rules out matching the full prefix on these exact episodes for any selector that must supply two unmodified frames to this model. "
                  "It does not bound compression, masking, another model, or unseen episodes.", "",
                  "| Rendering | Training | Seeds | Original selector | Hindsight path | Hindsight reset |",
                  "|---|---|---|---:|---:|---:|"])
    for version, data in summary["data"].items():
        for name, panel in data["conditions"].items():
            matched = panel["matched"]
            arms = [matched.get(k+" minus full") for k in ("archived_DP","hindsight_path","hindsight_reset")]
            if all(arms) and all(x["seeds"] == arms[0]["seeds"] for x in arms):
                lines.append("| "+" | ".join([VERSIONS[version],name,seed_ids(arms[0])]+[fmt(r) for r in arms])+" |")
    lines.extend(["", "### Is the change specific to one horizon?", "",
                  "| Rendering | World model training | Seeds | Mixed DP − full at +6 | Mixed DP − full at +12 |",
                  "|---|---|---|---:|---:|"])
    for version, data in summary["data"].items():
        for name, panel in data["conditions"].items():
            gap = panel["focus_minus"].get("full")
            if gap:
                lines.append(f"| {VERSIONS[version]} | {name} | {seed_ids(gap)} | "
                             f"{fmt(gap, 'mixed_6')} | {fmt(gap, 'mixed_12')} |")
    lines.extend(["", "### Same original policy on each frozen world model", "",
        "Archived DP denotes the original final-query world model’s fitted selector, held fixed. "
        "Replica retrains the final-query world model with the same CPU implementation and number of frozen base evaluations as balanced. "
        "A positive gap favors the full prefix.", "",
        "| Rendering | World model | Seeds | Early gap | Final gap | Mixed gap |",
        "|---|---|---|---:|---:|---:|"])
    for version, data in summary["data"].items():
        for name, panel in data["conditions"].items():
            gap = panel["matched"].get("archived_DP minus full")
            if gap:
                lines.append("| "+" | ".join([VERSIONS[version],name,seed_ids(gap)]+[fmt(gap,k) for k in METRICS[:3]])+" |")
    if summary.get("stage_timing"):
        lines.extend(["", "### Which stage of world-model training matters?", "",
            "This post-hoc experiment holds the original selector and its retained frames fixed. "
            "We cross the training times of the recent-frame predictor and the history adapter on CPU. "
            "Each adapter learns the residual of its own frozen predictor. All times uses the 50/50 schedule. "
            "The gap is the original selector’s MSE minus full-history MSE.", "",
            "| Rendering | Recent training | History training | Full history | Fixed selector | Mixed gap, 95% CI |",
            "|---|---|---|---:|---:|---:|"])
        timing = {"replica": "Final", "balanced": "All times"}
        for v, data in summary["stage_timing"].items():
            for name, row in data["rows"].items():
                base, adapter = name.split("_")
                lines.append(f"| {VERSIONS[v]} | {timing[base]} | {timing[adapter]} | "
                             f"{fmt(row['full'],interval=False)} | {fmt(row['fixed'],interval=False)} | {fmt(row['gap'])} |")
        lines.extend(["", "Each effect changes one stage from final to all times. A positive change in the gap favors full history. "
                      "The interaction subtracts the first history effect from the second.", "",
                      "| Rendering | Change | Earlier gap change | Last gap change | Mixed gap change |",
                      "|---|---|---:|---:|---:|"])
        for v, data in summary["stage_timing"].items():
            for label, m in data["effects"].items():
                lines.append("| "+" | ".join([VERSIONS[v],label]+[fmt(m,k) for k in METRICS[:3]])+" |")
    lines.extend(["", "### Which component changed?", "",
                  "Each row compares world model training schedules. The main selector is retrained. "
                  "Fixed-selector rows reuse the same eviction policy across both world models, "
                  "which isolates how the frozen world model uses the retained pair.", "",
                  "| Rendering | Change | Selector or quantity | Seeds | Early | Final | Mixed |",
                  "|---|---|---|---|---:|---:|---:|"])
    for version, data in summary["data"].items():
        for name, changes in data["changes"].items():
            for key in ["gap", "archived_gap", "full", "archived_DP", FOCUS, *sorted(k for k in changes if "_fixed_" in k)]:
                if key in changes:
                    record = changes[key]
                    lines.append("| "+" | ".join([VERSIONS[version], name.replace("_minus_", " − "),
                                                 "DP − full" if key == "gap" else key, seed_ids(record)]
                                                 + [fmt(record, k) for k in METRICS[:3]])+" |")
    lines.extend(["", "## Learned selectors and controls", "",
                  "Selector names give the start, feedback schedule and learning rule. B0 denotes "
                  "the unchanged supervised start. CE continues training on fixed-survivor soft labels. "
                  "Imitation and observed-future DP use the same policy and optimizer. Cold starts "
                  "isolate the target without prior outcome supervision. Sampled uses 16 trajectories "
                  "with a leave-one-out baseline and the same dense training cost table.", "",
                  "Post-hoc hindsight_path optimizes all deletes jointly with access to observed futures. "
                  "Hindsight_reset may also recover discarded frames. These give lower bounds on achievable "
                  "mixed error. Masked_early_full_final knows which query is last and has an unlimited archive. "
                  "None is a deployable two-slot policy.", "",
                  "The comparison uses project adaptations. PaFu-KV uses an auxiliary attention model. "
                  "FrameMorrow online retains frames, while published variants may revisit the prefix. "
                  "Compress to Remember (PACC) produces synthetic tokens. SPACE consults a utility bank. "
                  "Full-history and mismatched inputs are diagnostic controls. These methods differ in "
                  "deployment cost and information access. The scores measure forecasting only.", "",
                  "Each row reports that method’s means. The last column is the primary selector "
                  "minus the row method on their common seeds. Intervals for matched starts, all "
                  "horizons and query weights are in the linked JSON."])
    for version, data in summary["data"].items():
        for name, panel in data["conditions"].items():
            arms = panel["arms"]
            if not arms:
                continue
            lines.extend(["", f"### {VERSIONS[version]} · {name}", "",
                          "| Arm | Seeds | Early | Final | Mixed | Equal-query | Paired seeds | DP − arm, mixed |",
                          "|---|---|---:|---:|---:|---:|---|---:|"])
            for key in sorted(arms, key=lambda k: (k != FOCUS, k != "full", k)):
                result = arms[key]
                gap = panel["focus_minus"].get(key)
                lines.append("| "+" | ".join([key, seed_ids(result)] +
                                             [fmt(result, k, False) for k in METRICS]+
                                             [seed_ids(gap), fmt(gap)])+" |")
    if summary.get("precision"):
        lines.extend(["", "## Numerical replay of final-only supervision", "",
              "The historical training run read cached final-query pair losses. The matched refit regenerates them "
              "on the same GPU as the all-time arm. We independently replay the three rounds of supervised initialization "
              "using the archived costs. The last columns check exact equality of sampled pools and normalized label hashes "
              "with the original run. The original fixed selector and fresh refit are reported separately.", "",
              "| Rendering | Seed | Original cost device | Largest absolute cost change | Initial label change, max | Pools restored | Labels restored |",
              "|---|---:|---|---:|---:|---|---|"])
        for obj in summary["precision"]:
            lines.append(f"| {VERSIONS[obj['version']]} | {obj['seed']} | {obj['archive_gpu']} | "
                f"{obj['max_cost_difference']:.3g} | {obj['initial_label_max']:.3g} | "
                f"{obj['original_pool_hash_restored']} | {obj['original_label_hash_restored']} |")
    if c["missing"] or c["cross_missing"]:
        lines.extend(["", "## Pending stages", "",
                      "| Rendering | Seed | World model | Required | Optional cross-evaluation |",
                      "|---|---|---|---|---|"])
        for item in c["cells"]:
            missing = item["missing"] + item["incomplete"]
            cross = item["condition"] in ("final", "balanced") and "cross" not in item["optional"]
            if missing or cross:
                lines.append(f"| {VERSIONS[item['version']]} | {item['seed']} | {item['condition']} | "
                             f"{', '.join(missing) or '—'} | {'pending' if cross else '—'} |")
    return "\n".join(lines)+"\n"


def overview(summary):
    """Short, reader-facing companion to the complete tables and all seed-level diagnostics."""
    text = ["# PushT · Does full history still lose after training at every query?", "",
            "[Paired results](results.md) · [Design](protocol.md) · [Execution](execution.md) · [Data](summary.json)", ""]
    status = summary["coverage"]
    text.append(f"{status['received']} of {status['required']} required stages verified. "
                "Tables here show only three-seed results. We omit the selector’s comparison with itself.")
    text.extend(["", "## Timing control", "",
                "Lower is better. Mixed MSE gives half the weight to the last query and half to the earlier mean. "
                "We refit the retention policy for each frozen world model. The original and all-time arms use "
                "the same episodes, input and output projections, number of training examples and update counts. "
                "Full history sees all eligible older frames. Our policy can keep two. Both also see four recent frames.", "",
                "| Rendering | World model training | Full history | Our selector | Ours − full, 95% CI |",
                "|---|---|---:|---:|---:|"])
    def ready(r, interval=False):
        return fmt(r, interval=interval) if r and r["complete"] else "—"
    def panel(v, c):
        return summary["data"][v]["conditions"][c]
    def result(v, c, method):
        return ready(panel(v,c)["arms"].get(method))
    for v in ("v5b","v5c"):
        for c, desc in [("final","Final only"),("balanced","All times, 50/50")]:
            a = panel(v,c)
            text.append(f"| {VERSIONS[v]} | {desc} | {result(v,c,'full')} | {result(v,c,FOCUS)} | "
                        f"{ready(a['focus_minus'].get('full'), True)} |")
    text.extend(["","With final-only world-model training the entire advantage came from earlier queries. "
                 "Training both the recent model and its history adapter at every query reverses that advantage. "
                 "The same reversal appears with the original policy held fixed, with the CPU replica of final-only training, "
                 "with uniform query weighting and with an output projection fit on all training times.", "",
                 "The following differences are our MSE minus full-history MSE. Each interval pairs the same episodes and seeds.", "",
                 "| Rendering | World model training | Earlier queries, 95% CI | Last query, 95% CI |",
                 "|---|---|---:|---:|"])
    for v in ("v5b","v5c"):
        for c, desc in (("final","Final only"), ("balanced","All times, 50/50")):
            gap = panel(v,c)["focus_minus"].get("full")
            if gap and gap["complete"]:
                text.append(f"| {VERSIONS[v]} | {desc} | {fmt(gap,'early')} | {fmt(gap,'terminal')} |")
    if summary.get("stage_timing"):
        text.extend(["", "### Which training change reversed the ranking?", "",
             "We held the original selector and the frames it kept fixed. We changed when the recent-frame predictor "
             "and its history adapter were trained, fitting each adapter against its own frozen predictor. "
             "Training the history adapter at every query was sufficient to reverse the ranking in both renderings. "
             "Changing the recent-frame predictor alone left the point estimates in favor of two frames, with an inconclusive clean result. "
             "These are post-hoc checks with the original selector, so its scores differ from the refits above.", "",
             "| Recent training | History training | Clean, fixed selector − full | Distractors, fixed selector − full |",
             "|---|---|---:|---:|"])
        timing = {"replica": "Final", "balanced": "All times"}
        for k in summary["stage_timing"]["v5b"]["rows"]:
            row = [timing[part] for part in k.split("_")]
            row.extend(fmt(summary["stage_timing"][v]["rows"][k]["gap"]) for v in ("v5b","v5c"))
            text.append("| "+" | ".join(row)+" |")
    text.extend([
                 "", "## Is the two-frame budget the limiting factor?", "",
                 "The hindsight path oracle jointly minimizes the mixed loss over every irreversible deletion sequence, "
                 "using the observed futures. It bounds the performance of any policy constrained to supply two actual "
                 "frames to the same frozen model. The reset oracle can even reuse discarded frames. These are diagnostic bounds.", "",
                 "| Rendering | World model saw | Full history | Best path | Best reset | Retrained selector |",
                 "|---|---|---:|---:|---:|---:|"])
    for v in ("v5b","v5c"):
        for c, desc in (("balanced","Full prefixes"), ("exposure","Full prefixes and pairs")):
            text.append("| "+" | ".join([VERSIONS[v],desc]+[result(v,c,k) for k in ("full","hindsight_path","hindsight_reset",FOCUS)])+" |")
    text.extend(["", "For the 50/50 model trained on full prefixes alone, even the reset oracle loses on these episodes. "
                 "Giving the model two-frame inputs during training creates room for an oracle to beat full history. "
                 "Our selector still trails full history on both renderings. The oracle knows outcomes that are unavailable at deployment.",
                 "", "### Does using two frames help compared with masking the archive?", "",
                 "We disable the archive in the same frozen model and keep the four recent frames. "
                 "Negative differences favor our selector. The result on distractors changes sign when the world model "
                 "also learns from randomly sampled pairs.", "",
                 "| Rendering | World model saw | Masked | Our selector | Ours − masked, 95% CI |",
                 "|---|---|---:|---:|---:|"])
    for v in ("v5b","v5c"):
        for c, desc in (("balanced","Full prefixes"), ("exposure","Full prefixes and pairs")):
            gap = panel(v,c)["focus_minus"].get("masked")
            text.append(f"| {VERSIONS[v]} | {desc} | {result(v,c,'masked')} | {result(v,c,FOCUS)} | {ready(gap,True)} |")
    text.extend([
                 "", "## What changes when the forecast target changes?", "",
                 "A common supervised start has already seen observed-future labels. The random start isolates the target more cleanly. "
                 "Positive differences favor the imitation target. This is a controlled output-imitation adaptation of Learning-to-Memorize.", "",
                 "| Rendering | Start | Observed future | Full-forecast imitation | Observed − imitation, 95% CI |",
                 "|---|---|---:|---:|---:|"])
    for v in ("v5b","v5c"):
        for s, label in (("terminal","Supervised"),("cold","Random"),("mixed","Mixed supervised")):
            dp, im = s+"_mixed_DP", s+"_mixed_imitate"
            contrast = panel(v,"balanced")["matched"].get(dp+" minus "+im)
            text.append(f"| {VERSIONS[v]} | {label} | {result(v,'balanced',dp)} | {result(v,'balanced',im)} | {ready(contrast,True)} |")
    text.extend(["","## Baselines on the same all-time world model", "",
                 "Each difference subtracts that row’s MSE from our primary selector’s MSE. "
                 "Negative values favor our selector. Lower absolute MSE is better.", "",
                 "| Method | Clean | Ours − row, 95% CI | Distractors | Ours − row, 95% CI |",
                 "|---|---:|---:|---:|---:|"])
    for name,label in [
        (FOCUS,"Our selector"),("terminal_mixed_imitate","Full-forecast imitation"),
        ("terminal_mixed_CE","Continued supervision"),("terminal_mixed_sampled","Sampled policy gradient"),
        ("pafu_write","PaFu-KV write once"),("pafu_rescore","PaFu-KV rescore"),
        ("pafu_write_balanced","PaFu-KV write once, all-time auxiliary"),
        ("pafu_rescore_balanced","PaFu-KV rescore, all-time auxiliary"),
        ("space_paper","SPACE with reservoir continuation"),("space_held","SPACE with last command"),
        ("fm_ijepa_online","FrameMorrow online, I-JEPA"),("fm_dinov2_online","FrameMorrow online, DINOv2"),
        ("weaver_sparse","WEAVER sparse"),("fifo","FIFO"),("uniform","Uniform reservoir"),
        ("masked","Masked archive"),("A0","Recent frames only"),("A-empty","Separately trained empty archive"),
        ("full","Full history"), ("full_swap","Another episode’s full history"),
        ("pacc_recurrent","Compress to Remember, recurrent"),("pacc_full","Compress to Remember, full prefix"),
        ("fm_ijepa_published","FrameMorrow full prefix, I-JEPA"),("fm_dinov2_published","FrameMorrow full prefix, DINOv2")]:
        row = [label]
        for v in ("v5b","v5c"):
            row.extend([result(v,"balanced",name), ready(panel(v,"balanced")["focus_minus"].get(name),True)])
        text.append("| "+" | ".join(row)+" |")
    text.extend(["", "SPACE uses a utility bank. Online FrameMorrow keeps larger descriptors. Full-prefix methods can "
                 "revisit old frames. Compress to Remember combines information into synthetic tokens. Only the matched router "
                 "comparison isolates the supervision target.", "",
                 "All results are adapted forecast comparisons on 32 development families with three siblings and three paired seeds. "
                 "The 95% intervals resample families and condition on the fits. They are unadjusted for multiple contrasts. "
                 "This experiment does not evaluate executed robot actions."])
    replay = summary.get("precision", [])
    if len(replay)==6 and all(z["original_pool_hash_restored"] and z["original_label_hash_restored"] for z in replay):
        text.extend(["", "## Why do the fresh final-only results differ slightly from the archive?", "",
            "Five archived pair tables were made on a different GPU and PyTorch version. Regenerating them "
            "on the paired hardware changed individual forecast costs by at most "
            f"{max(z['max_cost_difference'] for z in replay):.2g}. "
            "Normalizing nearly tied costs can amplify tiny differences before the supervised warm start. "
            f"The largest change in an initial deletion probability was {max(z['initial_label_max'] for z in replay):.3f}. "
            "Replaying the archived costs restored the exact original supervised pools and probability labels "
            "for all six fits. Both versions of the selector show the timing reversal."])
    return "\n".join(text)+"\n"


def report(out, partial=False):
    if not (out/"protocol.md").is_file():
        raise FileNotFoundError(out/"protocol.md")
    coverage = []
    weights = bootstrap_weights()
    data = {v: summarize(out, v, weights, coverage) for v in VERSIONS}
    missing, cross = {}, []
    for cell_info in coverage:
        key = "{version}/{seed}/{condition}".format(**cell_info)
        pending = cell_info["missing"] + cell_info["incomplete"]
        if pending:
            missing[key] = pending
        if cell_info["condition"] in ("final", "balanced") and "cross" not in cell_info["optional"]:
            cross.append(key)
    if missing and not partial:
        raise ValueError("Missing required stages. Use --partial for an interim report. "+json.dumps(missing))
    status = dict(required=sum(len(x["expected"]) for x in coverage),
                  received=sum(len(x["received"]) for x in coverage),
                  missing=missing, cross_received=12-len(cross), cross_missing=cross, cells=coverage)
    precision = [json.loads(p.read_text()) for p in sorted(out.glob('v*/*/final/precision.json'))]
    bounds = [x for x in coverage if "bounds" in x["optional"]]
    replay = {(z["version"], z["seed"]) for z in precision
              if z["original_pool_hash_restored"] and z["original_label_hash_restored"]}
    checks = not cross and len(bounds) == 30 and replay == {(v, s) for v in VERSIONS for s in SEEDS}
    if not partial and not checks:
        raise ValueError(f"Incomplete diagnostics: {len(cross)} cross-evaluations missing, "
                         f"{len(bounds)}/30 hindsight bounds, {len(replay)}/6 archived replays")
    summary = dict(complete=not missing and checks, coverage=status, data=data, precision=precision, selector_seeds=SEEDS, focus=FOCUS,
                   bootstrap=BOOTSTRAP, draws=DRAWS, job=os.getenv("SLURM_JOB_ID"))
    if all((out/"stages"/f"{v}-{s}.json").is_file() for v in VERSIONS for s in SEEDS):
        summary["stage_timing"] = timing_by_stage(out, weights)
    elif not partial:
        raise ValueError("Incomplete post-hoc stage crossings")
    for name, text in (("summary.json", json.dumps(summary, allow_nan=False, indent=2)+"\n"),
                       ("results.md", render(summary)), ("README.md", overview(summary))):
        tmp = out / f".{name}.{os.getpid()}.tmp"
        tmp.write_text(text)
        tmp.replace(out/name)
    print("Verified", status["received"], "of", status["required"], "stages")
    print("Pending cross-evaluations", cross)
    print("Saved", out/"results.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report(args.out, args.partial)
