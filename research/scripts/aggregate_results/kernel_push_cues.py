"""Post-fit PushT marker audit. Inspects archived decisions only."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results.unified_retention import SEEDS, arrays, check, digest, read


ROOT = Path("runs/sampled_value_20261221")
TUNED = Path("runs/unified_tuning_20261220")
VERSIONS = {"clean": "v5b", "distractors": "v5c"}
SOURCE = "acquisition_pusht_20261212"
# Same validation-only receipt as acquisition_sparse_survival.reference.
MARKER_SHA = "1d3a4f6ae21ad7492c996fc8535424c6fa2ba39a6877d4288049a2de0c9ff110"
MIXED = {"mixed_mixed_sampled": "Cached sampled gradient",
         "mixed_mixed_DP": "Exact gradient",
         "mixed_mixed_imitate": "Full-forecast imitation"}


def validation(archive, scratch, version):
    manifest = read(archive / SOURCE / version / "inputs.json")
    index = scratch / "pusht" / manifest["source"] / "observation_index.json"
    check(digest(index) == manifest["index"], "Changed episode manifest")
    rows = [r for r in read(index)["records"] if r["split"] == "validation"]
    ids = [r["id"] for r in rows]
    families = [r["family_id"] for r in rows]
    query = np.asarray([r["query_frame"] for r in rows])
    groups = read(scratch / "reproduction" / SOURCE / version / "groups.json")
    check(families == groups and len(set(ids)) == len(ids) == 96, "Validation order or ID mismatch")
    check(set(ids) == {f"{f}_s{i}" for f in set(groups) for i in range(3)}
          and all(i.startswith(f+"_s") for i, f in zip(ids, groups)), "Sibling IDs")
    names, group, counts = np.unique(groups, return_inverse=True, return_counts=True)
    check(len(names) == 32 and np.all(counts == 3), "Need 32 complete families")
    return ids, families, group, query, manifest["index"]


def checked_pair(pair, query):
    pair = np.asarray(pair)
    check(pair.shape == (96, 2) and pair.dtype.kind in "iu" and np.all(pair[:, 0] >= 0)
          and np.all(pair[:, 0] < pair[:, 1]) and np.all(pair[:, 1] <= query-4),
          "Invalid greedy terminal pair")
    return pair


def verify_runs(archive, scratch, reports, weights, variant, roots):
    version = VERSIONS[variant]
    ids, families, group, query, index = validation(archive, scratch, version)
    saved = {label: [] for label in [*roots, *MIXED.values()]}
    receipts = {}
    for seed, actor in SEEDS.items():
        suffix = Path("pusht_query_shift_20261220") / version / str(seed) / "balanced"
        world = read(reports / suffix / "world.json")
        sha = world["sha256"]
        check((world["version"], world["seed"], world["condition"]) == (version, seed, "balanced")
              and sha == digest(weights / suffix / "reader.pt"), "Frozen checkpoint mismatch")
        checksums = {"world": sha}
        observed = {}
        for stage in ("controls", "learned_mixed"):
            path = reports / suffix / (stage+".json")
            item = read(path)
            checksums[stage] = digest(path)
            check((item["version"], item["seed"], item["actor"], item["condition"], item["stage"],
                   item["world"]) == (version, seed, actor, "balanced", stage, sha),
                  "Mismatched all-query comparison")
            if stage == "controls":
                check(item["meta"]["groups"] == families, "Mismatched all-query families")
                np.testing.assert_array_equal(item["meta"]["q"], query)
            else:
                for key, title in MIXED.items():
                    pair = checked_pair(item["meta"]["diagnostics"][key]["kept"], query)
                    saved[title].append((pair, np.asarray(item["methods"][key]["terminal"])))
        for label, root in roots.items():
            folder = root / "fits/pusht" / variant / str(seed)
            meta = read(folder / "scores.json")
            identity = tuple(meta[k] for k in ("env", "variant", "seed", "actor_seed", "budget",
                                              "ntrain", "neval", "epochs", "paths", "smoke"))
            check(identity == ("pusht", variant, seed, actor, 2, 2880, 96,
                               30 if root == TUNED else 3, 16, False), f"Wrong fit {folder}")
            check(meta["sources"]["unified_pusht.py"] == digest(Path("scripts/train_scorer/unified_pusht.py"))
                  and meta["sources"]["protocol.md"] == digest(root / "protocol.md"), "Source mismatch")
            for field, filename in (("records", "records.npz"), ("policy", "policy.pt")):
                check(meta[field] == digest(folder / filename), f"Changed {folder / filename}")
            choice = TUNED if root == TUNED else ROOT / "kernel"
            check(meta["selection"] == digest(choice / "selection.json"), "Selection mismatch")
            if root != TUNED:
                check(meta["world_sha256"] == sha, "Wrong all-query world model")
            if root == ROOT / "refinement":
                lock = root / "selection.json"
                check(meta["development_lock"] == digest(lock)
                      and meta["setting"] == read(lock)["setting"], "Refinement mismatch")
            observed[root] = meta
            if root == ROOT / "prior":
                from scripts.aggregate_results.kernel_transfer import check_prior
                checksums["prior_work"] = check_prior(meta, observed[TUNED], observed[ROOT / "transfer"])
                checksums["prior_policy"] = meta["prior"]["policy"]
            records = arrays(folder / "records.npz")
            np.testing.assert_array_equal(records["row"], np.arange(2880, 2976))
            np.testing.assert_array_equal(records["steps"]+5, query)
            np.testing.assert_array_equal(records["group"], group)
            np.testing.assert_allclose(records["terminal"], records["final_loss"], atol=1e-5)
            saved[label].append((checked_pair(records["kept"], query), records["terminal"]))
            checksums[label] = meta["records"]
        receipts[seed] = checksums
    return ids, group, query, saved, {"index": index, "seeds": receipts}


def measure(archive, variant, verified, draws):
    ids, group, query, saved, receipts = verified
    path = archive / "matched_targets_20261210/pusht" / VERSIONS[variant] / "validation_marker_frames.json"
    check(digest(path) == MARKER_SHA, "Marker timing receipt mismatch")
    labels = read(path)
    check(set(ids) == set(labels), "Validation marker IDs mismatch")
    times = np.asarray([labels[i] for i in ids])
    check(times.shape == (96, 3) and times.dtype.kind in "iu" and np.all(np.diff(times) == 1)
          and np.all(times[:, 0] >= 2) and np.all(times[:, -1] <= query-4), "Invalid timing")
    for g in range(32):
        check(len(np.unique(times[group == g], axis=0)) == len(np.unique(query[group == g])) == 1,
              "Inconsistent sibling clocks")

    def family(values):
        return np.bincount(group, weights=values.mean(0)) / 3

    def interval(values):
        low, high = np.percentile(values[draws].mean(1), (2.5, 97.5))
        return [float(values.mean()), float(low), float(high)]

    summary, hits = {}, {}
    for name, fits in saved.items():
        pairs, mse = map(np.stack, zip(*fits))
        check(mse.shape == (3, 96) and np.isfinite(mse).all(), "Incomplete terminal losses")
        count = (pairs[..., None] == times[None, :, None, :]).any(-1).sum(-1)
        hit = count > 0
        hits[name] = hit
        summary[name] = dict(any_pct=interval(100 * family(hit)), two_pct=interval(100 * family(count == 2)),
                             hits_per_seed=hit.sum(1).tolist(), terminal_mse=interval(family(mse)))
    for name, hit in hits.items():
        summary[name]["versus"] = {other: interval(100 * family(hit.astype(float)-old))
                                   for other, old in hits.items() if other != name}
    return dict(methods=summary, receipts=receipts)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refined", action="store_true", help="Include the locked landmark follow-up")
    mode.add_argument("--prior", action="store_true", help="Include the actor initialized by the tuned network")
    args = parser.parse_args()
    archive = Path(os.environ["PUSHT_ARCHIVE_RUNS"])
    scratch = Path(os.environ["BM_SCRATCH"])
    reports = Path(os.environ.get("PUSHT_QUERY_RUNS", Path.home() / "cv-query-shift-20261220/runs"))
    weights = Path(os.environ.get("PUSHT_WORK_ROOT", Path.home() / "cv-query-weights-20261220"))
    roots = {"Tuned policy gradient": TUNED, "Direct transfer": ROOT / "transfer"}
    output = ROOT / ("refinement" if args.refined else "transfer")
    if args.refined:
        setting = read(output / "selection.json")["setting"]
        check(setting in ("pool", "relative", "incoming"), "Unknown refinement")
        if setting != "incoming":
            roots[f"Refined ({setting})"] = output
    elif args.prior:
        output = ROOT / "prior"
        roots["Actor with tuned initialization"] = output
    # No timing label is opened until every requested evaluation has been verified.
    verified = {v: verify_runs(archive, scratch, reports, weights, v, roots) for v in VERSIONS}
    for left, right in zip(verified["clean"][:3], verified["distractors"][:3]):
        np.testing.assert_array_equal(left, right)
    draws = np.random.default_rng(190920).integers(32, size=(20000, 32))
    results = {v: measure(archive, v, r, draws) for v, r in verified.items()}
    lines = ["# PushT marker retention at the final query", "",
             "This post hoc check matches each pair of retained frame indices to the three annotated "
             "marker frames for the same validation video. The model predicts at every query. The "
             "reported MSE averages +6 and +12 at the last query only. A retained marker does not "
             "establish that the world model used it.", "",
             "Counts correspond to seeds 17, 29 and 43, each with 96 videos. Pointwise 95% intervals "
             "resample 32 families jointly 20,000 times after averaging three siblings and three fits. "
             "The cached sampled, exact and imitation controls start from mixed supervision. "
             "The prior tuned fits identify the world model by the pinned adapter, variant and seed. "
             "The new fits also record the checkpoint digest.", ""]
    if args.refined and setting == "incoming":
        lines += ["The selected setting reuses the direct transfer.", ""]
    elif args.prior:
        lines += ["The [initialized actor](protocol.md) uses the same 30-pass tuned checkpoint as the "
                  "policy-gradient row, then adds three backward passes. The direct transfer uses only "
                  "the three backward passes. Deployment combines the fitted residual with one eighth "
                  "of the frozen initialization logits. This exploratory comparison changes training cost. "
                  "The [paired report](results.md) accounts for both stages.", ""]
    for version, result in results.items():
        lines += [f"## {version.capitalize()}", "",
                  "| Policy | At least one (%) [95% CI] | Both (%) | Hits by seed | Final MSE |",
                  "|---|---:|---:|---|---:|"]
        for name, row in result["methods"].items():
            m, lo, hi = row["any_pct"]
            hits = ", ".join(map(str, row["hits_per_seed"]))
            lines.append(f"| {name} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {row['two_pct'][0]:.2f} "
                         f"| {hits} | {row['terminal_mse'][0]:.6f} |")
        lines += ["", "| Actor | Comparator | Marker rate difference (pp) [95% CI] |", "|---|---|---:|"]
        for name in list(roots)[1:]:
            for other, (m, lo, hi) in result["methods"][name]["versus"].items():
                lines.append(f"| {name} | {other} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    (output/"marker_retention.md").write_text("\n".join(lines))
    (output/"marker_retention.json").write_text(json.dumps(
        dict(marker_sha256=MARKER_SHA, bootstrap_seed=190920, draws=20000, results=results),
        indent=2, allow_nan=False) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
