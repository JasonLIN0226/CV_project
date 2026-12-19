"""Rehearse the sealed-off A6 content test on known v5c validation families."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_transfer as T
from scripts.train_scorer.optimization_pusht_warm import write_json

PRIMARY = "A6_two"
PLANNED = ("A0", "A-empty", "masked", "alternative_sibling")
CHECKS = {"A0": "A0", "A-empty": "A-empty", "masked": "masked", "full": "A6",
          "FIFO": "fifo", "reservoir": "reservoir", "max_distance": "diversity",
          "A4_on_A6": "common", PRIMARY: "own"}


def guard(event, args):
    A.block_private(event, args)
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if ("observations" in p.parts or "evaluation" in p.parts or p.name == "observation_index.json"
                or p.name.startswith("cog_evaluation")):
            raise PermissionError("This rehearsal accepts only existing development packs")


def sibling_indices(groups):
    g = np.asarray(groups)
    ix = np.stack([np.flatnonzero(g == key) for key in sorted(set(g))])
    if ix.shape[1] != 3:
        raise ValueError("Require three siblings in each physical family")
    donors = np.empty((2, len(groups)), dtype=np.int64)
    for k in (1, 2):
        donors[k-1, ix] = np.roll(ix, k, axis=1)
    return ix, torch.from_numpy(donors)


def verify_inputs(d, ctx, donors):
    for who in donors:
        if (who == torch.arange(len(who))).any():
            raise ValueError("Self donor")
        for x in (d["q"], d["actions"]):
            if not torch.equal(x, x[who]):
                raise ValueError("Sibling controls or times differ")
        torch.testing.assert_close(ctx, ctx[who], atol=1e-4, rtol=0.)


def scorer(path, expected):
    if A.sha(path) != expected:
        raise ValueError(f"Changed selector {path}")
    m = A.F.R.Scorer()
    m.load_state_dict(A.load(path, "cpu"))
    return m.eval().requires_grad_(False)


def restore(work, reports, cfg, seed):
    version = cfg["variant"]
    root = work / cfg["world_model"] / version
    (base, adapter), original = T.restore(root, seed, "cpu")
    common = root / f"reader_{seed}"
    weights = A.load(common / "reader.pt", "cpu")
    empty = A.Reader(True)
    empty.load_state_dict(weights["empty"])
    empty.eval().requires_grad_(False)
    teacher = scorer(common / "selector.pt", original["checkpoint_sha256"]["selector.pt"])
    actors, refs = {}, {}
    for key, prefix, study in (("observed", "transfer", cfg["selector"]),
                               ("imitation", "imitation", cfg["imitation"][str(seed)])):
        folder = work / study / version / f"reader_{seed}"
        report = reports / study.removesuffix("_retry1") / version / f"{prefix}_{seed}.json"
        refs[key] = json.loads(report.read_text())
        fit = refs[key]["fit"]
        if (fit != json.loads((folder / "fit.json").read_text())
                or fit["origin"] != original["checkpoint_sha256"]
                or fit["bases_sha256"] != original["bases"]
                or fit["train_sha256"] != original["inputs"]
                or fit["seed"] != seed or fit["selector"]["seed"] != A.SEEDS[seed]
                or fit["selector"]["updates"] != 1350):
            raise ValueError("Mismatched world model, training budget or seed")
        actors[key] = scorer(folder / "selector.pt", fit["checkpoints"]["selector.pt"])
    if any(refs["observed"]["fit"][key] != refs["imitation"]["fit"][key] for key in ("gpu", "torch")):
        raise ValueError("Unmatched observed and imitation hardware")
    hashes = dict(model=original["checkpoint_sha256"]["reader.pt"],
                  original=original["checkpoint_sha256"]["selector.pt"],
                  observed=refs["observed"]["fit"]["checkpoints"]["selector.pt"],
                  imitation=refs["imitation"]["fit"]["checkpoints"]["selector.pt"])
    return (base, adapter, empty, actors["observed"], actors["imitation"], teacher), refs, hashes


@torch.no_grad()
def score(d, b, models, donors):
    base, adapter, empty, actor, imitation, original = models
    q = d["q"]
    rows = torch.arange(len(q))
    ctx = A.context(d, rows, q)
    verify_inputs(d, ctx, donors)
    recent = base(ctx)
    paths = {name: A.streaming(d, rows, policy) for name, policy in
             ((PRIMARY, actor), ("imitation", imitation), ("A4_on_A6", original), ("max_distance", None))}
    paths["FIFO"] = A.slot_indices(q, "fifo")[0]
    outputs = {}

    def loss(pred):
        return (pred @ b["basis"].T+b["offset"]-d["target"]).square().mean(-1)

    def predict(idx, mask, src=rows, correction=adapter):
        return loss(recent+correction(ctx, A.slots(d, src, q, idx, mask), mask))

    outputs["A0"] = loss(recent)
    idx, mask = A.slot_indices(q, "empty")
    outputs["A-empty"] = predict(idx, mask, correction=empty)
    outputs["masked"] = predict(idx, mask)
    outputs["full"] = predict(*A.slot_indices(q, "full"))
    valid = torch.ones_like(mask)
    for key, indices in paths.items():
        if not ((indices[:, 0] >= 0) & (indices[:, 0] < indices[:, 1]) & (indices[:, 1] <= q-A.R)).all():
            raise ValueError("Illegal pair")
        outputs[key] = predict(indices, valid)
    idx = paths[PRIMARY]
    for i, who in enumerate(donors):
        outputs[f"alternative_{i+1}"] = predict(idx, valid, who)
    outputs["alternative_sibling"] = .5*(outputs["alternative_1"]+outputs["alternative_2"])
    costs, calls = A.terminal_table(d, b, base, adapter)
    n = (q-A.R+1)*(q-A.R)//2
    if calls != n.sum().item():
        raise ValueError("Incomplete reservoir support")
    outputs["reservoir"] = costs.sum(1)/n[:, None]
    for key, indices in paths.items():
        reference = costs[rows, A.F.pair_id(indices[:, 0], indices[:, 1])]
        torch.testing.assert_close(outputs[key], reference, atol=5e-5, rtol=1e-5)
    return dict(scores={k: v.tolist() for k, v in outputs.items()}, paths={k: v.tolist() for k, v in paths.items()},
                recent_calls=len(q), adapter_calls=len(q)*(3+len(paths)+2)+calls,
                reservoir_pairs=calls, table_recent_calls=len(q))


def audit(result, refs, clock):
    record = refs["observed"][clock]
    alt = refs["imitation"][clock]
    changes = {a: sum(x != y for x, y in zip(result["paths"][a], v))
               for a, v in ((PRIMARY, record["kept"]["own"]), ("imitation", alt["kept"]),
                            ("A4_on_A6", record["kept"]["common"]))}
    errors = {}
    for arm, old in list(CHECKS.items()) + [("imitation", "imitation")]:
        archive = alt if arm == "imitation" else record
        delta = np.abs(np.asarray(result["scores"][arm])-np.asarray(archive["mse"][old]))
        errors[arm] = float(delta.max())
    return dict(path_changes=changes, max_error=errors,
                passed=not any(changes.values()) and max(errors.values()) < 5e-5)


def paired_stats(x, draws, cfg, clock):
    contrasts = {k: paired(x[PRIMARY]-v, draws) for k, v in x.items() if k != PRIMARY}
    adjustment = 1-cfg["terminal_reduction"] if clock == "terminal" else 1+cfg["earlier_tolerance"]
    required = PLANNED if clock == "terminal" else ("A0",)
    gates = {}
    for name in required:
        factor = adjustment if name in ("A0", "A-empty") else 1.
        point = paired(x[PRIMARY]-factor*x[name], draws)
        point.update(multiplier=factor, passed=bool(point["hi"] < 0 if clock == "terminal" else point["hi"] <= 0))
        gates[name] = point
    return dict(contrasts=contrasts, gates=gates, passed=all(v["passed"] for v in gates.values()),
                means={k: float(v.mean()) for k, v in x.items()},
                by_seed={k: v.mean(axis=1).tolist() for k, v in x.items()},
                by_family={k: v.mean(axis=0).tolist() for k, v in x.items()})


def aggregate(outputs, ids, cfg):
    opts = cfg["bootstrap"]
    if opts["quantiles"] != [.025, .975]:
        raise ValueError("Expected two-sided 95% intervals")
    draws = np.random.default_rng(opts["seed"]).integers(0, len(ids), (opts["family_draws"], len(ids)))
    result = {}
    for clock in cfg["clocks"]:
        x = {}
        for key in outputs[0][clock]["scores"]:
            array = np.stack([v[clock]["scores"][key] for v in outputs])
            if array.shape != (len(cfg["seeds"]), 96, 2) or not np.isfinite(array).all():
                raise ValueError("Check paired scores")
            x[key] = array[:, ids].mean(axis=(2, 3))
        result[clock] = paired_stats(x, draws, cfg, clock)
    return result


def render(result):
    t, early = [result["readout"][key] for key in ("terminal", "earlier")]
    lines = ["# Rehearsal on previously examined PushT v5c families", "",
             "**Development only.** This test reuses 32 families. It estimates no fresh-family effect. "
             "Each loss averages the three siblings and three fixed seed pairs. Errors use +6 and +12 standardized feature forecasts.", "",
             "[Protocol](protocol.md) · [Scores, checkpoint hashes and audits](development.json)", "",
             f"Archived forecast and greedy-path replay passed across all fits — {result['replay_passed']}.", "",
             "| Gate | Paired contrast with 95% interval | Passed |", "|---|---:|---|"]
    for label, r in (("Final", t), ("Earlier", early)):
        for name, e in r["gates"].items():
            lines.append(f"| {label} two slots − {e['multiplier']:.2f} × {name} | {uncertainty(e)} | {e['passed']} |")
    lines.extend(["", f"All four terminal requirements met — {t['passed']}. Earlier preservation met — {early['passed']}.",
                  "", "| Predictor and memory | Final MSE | Two slots − arm | Earlier MSE | Two slots − arm |",
                  "|---|---:|---:|---:|---:|"])
    for name in (PRIMARY, "A0", "A-empty", "masked", "alternative_sibling", "imitation", "A4_on_A6",
                 "FIFO", "reservoir", "max_distance", "full"):
        cells = []
        for block in (t, early):
            cells.extend([f"{block['means'][name]:.6f}",
                          "—" if name == PRIMARY else uncertainty(block["contrasts"][name])])
        lines.append("| "+name+" | "+" | ".join(cells)+" |")
    lines.extend(["", "An alternative sibling contributes image content at the primary selector's exact two timestamps. "
                  "The two donor errors are averaged after separate forecasts. Their planned actions, recent inputs and timing were checked. "
                  "I-JEPA, the per-horizon output projection, the world model and all three learned selectors remain frozen. "
                  "The primary adapter saw the full archive during training.", "",
                  "The early clock is twenty frames before the final query. Report this cost separately. "
                  "The imitation and A4 contrasts are diagnostics. No superiority over learned selectors or control performance is established here.", ""])
    return "\n".join(lines)


def run(args):
    sys.addaudithook(guard)
    out = args.out
    cfg = json.loads((out / "design.json").read_text())
    if (cfg["status"] != "development_only" or cfg["split"] != "validation" or cfg["variant"] != "v5c"
            or cfg["proposed_fresh_block"]["enabled"] or cfg["seeds"] != [list(s) for s in A.SEEDS.items()]
            or cfg["clocks"] != {"terminal": 0, "earlier": -20} or cfg["horizons"] != list(A.HORIZONS)):
        raise ValueError("Development-only configuration required")
    root = args.work / T.SOURCE / "v5c"
    if cfg["world_model"] != T.SOURCE or out.name != "acquisition_content_dev_20261212":
        raise ValueError("Invalid development path")
    if (out / "development.json").exists():
        raise FileExistsError("Existing rehearsal")
    signed = json.loads((out.parent / T.SOURCE / "v5c" / "inputs.json").read_text())
    for name, expected in [("validation.pt", signed["validation"]["sha256"]), ("bases.pt", signed["basis_sha256"])]:
        if A.sha(root / name) != expected:
            raise ValueError("Changed signed inputs")
    groups = json.loads((root / "groups.json").read_text())
    ids, donors = sibling_indices(groups)
    if ids.shape != (32, 3) or not all(group.startswith("cog_validation_") for group in groups):
        raise ValueError("Require validation families")
    val, b = [A.load(root / name, "cpu") for name in ("validation.pt", "bases.pt")]
    outputs, audits = [], []
    for seed in A.SEEDS:
        models, refs, hashes = restore(args.work, out.parent, cfg, seed)
        if any(r["families"] != groups or r["validation_sha256"] != signed["validation"]["sha256"] for r in refs.values()):
            raise ValueError("Unpaired development episodes")
        fit, checks = dict(seed=seed, hashes=hashes), {}
        for clock, offset in cfg["clocks"].items():
            tag = "_control" if offset else ""
            d = dict(p=val["p"], actions=val["actions"], q=val["q"]+offset,
                     **{k: val[k+tag] for k in ("target", "y", "squared")})
            fit[clock] = score(d, b, models, donors)
            checks[clock] = audit(fit[clock], refs, "control" if offset else "terminal")
            print(seed, clock, checks[clock])
        outputs.append(fit)
        audits.append(checks)
    passed = all(v["passed"] for a in audits for v in a.values())
    result = dict(scope="validation", config=cfg, audits=audits, replay_passed=passed,
                  job=os.environ["SLURM_JOB_ID"], software=str(torch.__version__),
                  hashes={p.name: A.sha(p) for p in (Path(__file__), Path(A.__file__), Path(T.__file__),
                                                     out / "design.json", out / "protocol.md", root / "bases.pt",
                                                     root / "validation.pt", root / "groups.json")},
                  groups=groups, donors=donors.tolist(), fits=outputs, readout=aggregate(outputs, ids, cfg))
    if not passed:
        write_json(out / f"replay_disagreement_{result['job']}.json", audits)
        raise ValueError("Archived forecasts or paths differ, investigate before lock")
    write_json(out / "development.json", result)
    (out / "development.md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
