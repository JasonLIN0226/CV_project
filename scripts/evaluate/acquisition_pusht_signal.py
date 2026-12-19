"""Post-fit audit of sibling-specific error and memory retention on PushT development."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.evaluate import acquisition_pusht as D
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_extra as E
from scripts.train_scorer import acquisition_pusht_rounds as C

STAGES = ("initial", "rounds", "additional")


def decompose(f, y):
    """Both tensors have family, sibling, horizon and coordinate axes."""
    f, y = f.double(), y.double()
    f0, y0 = f.mean(1, keepdim=True), y.mean(1, keepdim=True)
    a, b = f - f0, y - y0
    avg = lambda u: u.mean((1, 2, 3))
    err = avg((f - y).square())
    bias = avg((f0 - y0).square())
    signal, variance, covariance = avg(b.square()), avg(a.square()), avg(a*b)
    gain = 2*covariance - variance
    torch.testing.assert_close(err, bias + signal - gain, atol=1e-10, rtol=1e-10)
    dist = (f[:, :, None] - y[:, None]).square().mean((-1, -2))
    tied = dist == dist.amin(-1, keepdim=True)
    identify = (tied.double() / tied.sum(-1, keepdim=True)).diagonal(dim1=1, dim2=2).mean(1)
    return dict(mse=err, mean_error=bias, signal=signal, variation=variance, covariance=covariance,
                benefit=gain, nearest=identify)


def landscape(d, costs, actor, selected, marks, ids):
    t = d["q"]
    i, j = A.F.pairs(int(t.max()) - A.R + 1, t.device)
    valid = j[None] <= t[:, None] - A.R
    hit = torch.logical_or((marks[..., None] == i).any(1), (marks[..., None] == j).any(1)) & valid
    miss = valid & ~hit
    if not hit.any(1).all() or not miss.any(1).all():
        raise ValueError("Median trajectory lacks both hit and miss options")
    which = A.F.pair_id(selected[:, 0], selected[:, 1])
    rows = torch.arange(len(t))
    if not valid[rows, which].all():
        raise ValueError("Out-of-range choice")
    low = lambda mask: costs.masked_fill(~mask, torch.inf).amin(1)
    mean = lambda mask: (costs*mask).sum(1) / mask.sum(1)
    best = low(valid)
    best_mask = (costs == best[:, None]) & valid
    values = dict(
        uniform_hit=hit.sum(1)/valid.sum(1),
        stochastic_hit=A.risk(actor, d, hit.float(), rows, int(t.max())),
        greedy_hit=hit[rows, which].float(),
        best_hit=(hit & best_mask).sum(1)/best_mask.sum(1),
        mean_hit_minus_miss=mean(hit) - mean(miss),
        best_hit_minus_miss=low(hit) - low(miss),
        selected_minus_best=costs[rows, which] - best,
        selected_minus_uniform=costs[rows, which] - mean(valid))
    return {k: x.double()[ids].mean(1) for k, x in values.items()}


def summarize(packs):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    result = {}
    for arm in packs[0]:
        result[arm] = {}
        for key in packs[0][arm]:
            d = np.stack([x[arm][key].numpy() for x in packs])
            if not np.isfinite(d).all() or d.shape != (3, 32):
                raise ValueError(f"Malformed {arm} {key}")
            result[arm][key] = paired(d, draws)
    return result


def load_models(path, out, stage, seed, d):
    core = json.loads((out / f"reader_{seed}.json").read_text())
    for name, digest in core["train"]["checkpoint_sha256"].items():
        if A.sha(path / name) != digest:
            raise ValueError("Initial checkpoint changed")
    common = torch.tensor(core["terminal"]["kept"]["A4"])
    if stage == "initial":
        base, reader, actor = C.restore(path, "cpu")
        weights = A.load(path / "reader.pt", "cpu")
        full, empty = A.Reader(True).eval(), A.Reader(True).eval()
        full.load_state_dict(weights["full"])
        empty.load_state_dict(weights["empty"])
        return {"A0": (base, None, None, None), "A-empty": (base, empty, None, None),
                "A4": (base, reader, actor, common), "A6": (base, full, None, None)}
    models = {}
    if stage == "rounds":
        for arm in C.ARMS:
            saved = A.load(path / "rounds" / (arm+"_3.pt"), "cpu")
            base, reader, actor = C.restore(path, "cpu")
            reader.load_state_dict(saved["adapter"])
            actor.load_state_dict(saved["actor"])
            rows = torch.arange(len(d["q"]))
            models[arm] = (base, reader, actor, A.streaming(d, rows, actor))
    else:
        extra = json.loads((out / f"additional_{seed}.json").read_text())
        for arm in ("A5", "joint_adapter", "A7", "joint_empty"):
            saved = A.load(path / "additional" / (arm+".pt"), "cpu")
            base, reader, _, actor = E.resolve(path, saved, arm, "cpu")
            chosen = extra["arms"][arm]["terminal"]["kept"].get("own")
            models[arm] = (base, reader, actor, torch.tensor(chosen) if chosen else None)
    return models


@torch.no_grad()
def audit(args, stage, root, out, groups):
    d = A.load(root / "validation.pt", "cpu")
    b = A.load(root / "bases.pt", "cpu")
    ids = torch.tensor([[i for i, x in enumerate(groups) if x == f] for f in sorted(set(groups))])
    if ids.shape != (32, 3):
        raise ValueError("Unexpected grouping")
    t = d["q"]
    rows = torch.arange(len(t))
    ctx = A.context(d, rows, t)
    cue, marks, sibling, _ = D.pair_eval_inputs(args.source, args.version, groups, d, b)
    zeros, blank = A.slot_indices(t, "empty")
    full, all_valid = A.slot_indices(t, "full")
    both = ~blank
    target = d["target"][ids]
    result = []
    for seed in A.SEEDS:
        checks = {}
        for arm, (base, reader, actor, own) in load_models(root / f"reader_{seed}", out, stage, seed, d).items():
            recent = base(ctx)

            def forecast(idx, mask, source=rows):
                v = recent
                if reader is not None:
                    v = recent + reader(ctx, A.slots(d, source, t, idx, mask), mask)
                return v @ b["basis"].T + b["offset"]

            masked = forecast(zeros, blank)
            if arm in ("A0", "A-empty", "joint_empty"):
                checks[arm] = decompose(masked[ids], target)
                continue
            pred = forecast(full, all_valid) if arm == "A6" else forecast(own, both)
            own_scores = decompose(pred[ids], target)
            checks[arm] = own_scores
            checks[arm+".masked"] = decompose(masked[ids], target)
            checks[arm+".cue"] = decompose(forecast(cue, both)[ids], target)
            checks[arm+".wrong_cue"] = decompose(forecast(cue, both, sibling)[ids], target)
            if arm == "A6":
                wrong = forecast(full, all_valid, sibling)
            else:
                wrong = forecast(own, both, sibling)
                costs = E.table(d, b, base, reader).mean(-1)
                loss = costs[rows, A.F.pair_id(own[:, 0], own[:, 1])]
                direct = (pred - d["target"]).square().mean((-1, -2))
                torch.testing.assert_close(direct, loss, atol=5e-5, rtol=0.)
                checks[arm+".pairs"] = landscape(d, costs, actor, own, marks, ids)
            checks[arm+".wrong_own"] = decompose(wrong[ids], target)
            measures = {}
            for k, v in [("cue_minus_wrong", ("cue", "wrong_cue")), ("cue_minus_masked", ("cue", "masked")),
                         ("own_minus_masked", ("", "masked")), ("own_minus_wrong", ("", "wrong_own"))]:
                a, z = [checks[arm+"."+key] if key else checks[arm] for key in v]
                for metric in ("mse", "mean_error", "benefit"):
                    measures[k+"."+metric] = a[metric] - z[metric]
            checks[arm+".differences"] = measures
        result.append(checks)
        print("Finished", args.version, stage, seed)
    return dict(summary=summarize(result), family_values=[{
        arm: {k: v.tolist() for k, v in record.items()} for arm, record in x.items()} for x in result])


def write_report(x, stage, version, out):
    lines = ["# PushT visual supervision audit · " + version + " · " + stage, "",
             "[Estimator definitions and limitations](../signal_protocol.md) · [All paired intervals, per-seed and per-family values](signal_"+stage+".json)", "",
             "Terminal error averages both horizons. B is error in the family-average forecast. S is target variation within each family. G is the sibling-specific squared-error benefit of making distinct predictions. MSE equals B + S − G. Near measures how often the true sibling is the closest target. A6.cue restricts the full-history reader to two slots.", "",
             "| Readout | MSE | B | S | G [95% interval] | Near |", "|---|---:|---:|---:|---:|---:|"]
    for arm, v in x.items():
        if "mse" in v:
            lines.append(f"| {arm} | {v['mse']['diff']:.6f} | {v['mean_error']['diff']:.6f} | {v['signal']['diff']:.6f} | {uncertainty(v['benefit'])} | {v['nearest']['diff']:.3f} |")
    lines.extend(["", "## Forecast differences", "",
                  "Negative MSE differences favor the first history. Positive changes in G indicate a larger gain from making sibling-specific predictions. A wrong history comes from another sibling with identical timestamps.", "",
                  "| Contrast | MSE | B | G |", "|---|---:|---:|---:|"])
    for key, v in x.items():
        if not key.endswith(".differences"):
            continue
        for label in ["own_minus_masked", "own_minus_wrong", "cue_minus_masked", "cue_minus_wrong"]:
            cells = [uncertainty(v[label+"."+name]) for name in ["mse", "mean_error", "benefit"]]
            lines.append("| " + key.split(".")[0] + " " + label + " | " + " | ".join(cells) + " |")
    lines.extend(["", "## Two-slot pairs", "",
                  "A hit retains any marked frame. A negative hit-minus-miss difference favors cue retention. Uniform and stochastic rates are expectations. Best is the privileged hindsight minimum. A heterogeneous choice of companion frames or age can affect the cue contrasts.", "",
                  "| Reader | Uniform hit | Stochastic hit | Greedy hit | Best hit |", "|---|---:|---:|---:|---:|"])
    for key, v in x.items():
        if key.endswith(".pairs"):
            lines.append("| " + key.split(".")[0] + " | " + " | ".join(
                uncertainty(v[k]) for k in ["uniform_hit", "stochastic_hit", "greedy_hit", "best_hit"]) + " |")
    lines.extend(["", "| Reader | Mean hit − miss | Best hit − miss | Greedy − uniform | Greedy − best |",
                  "|---|---:|---:|---:|---:|"])
    for key, v in x.items():
        if key.endswith(".pairs"):
            lines.append("| " + key.split(".")[0] + " | " + " | ".join(
                uncertainty(v[k]) for k in ["mean_hit_minus_miss", "best_hit_minus_miss",
                                            "selected_minus_uniform", "selected_minus_best"]) + " |")
    lines.extend(["", "Intervals resample 32 physical families, conditional on the fixed reader and selector seeds. These post-fit diagnostics use development data and the action sequence from the recorded episodes."])
    (out / ("signal_"+stage+".md")).write_text("\n".join(lines) + "\n")


def check():
    torch.manual_seed(113)
    truth = torch.randn((32, 3, 2, 128), dtype=torch.float64)
    for f, g in [(truth, 1.), (truth.mean(1, keepdim=True).expand_as(truth), 0.), (-truth, -3.)]:
        x = decompose(f, truth)
        torch.testing.assert_close(x["benefit"], g*x["signal"])
    np.testing.assert_allclose(decompose(truth, truth)["nearest"], np.ones(32))
    uniform = decompose(truth[:, :1].expand_as(truth), truth)
    np.testing.assert_allclose(uniform["nearest"], np.full(32, 1/3))
    print("Family decomposition checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    args = parser.parse_args()
    check()
    stage = args.stage
    root = args.work / args.version
    out = args.out / args.version
    groups = json.loads((root / "groups.json").read_text())
    info = json.loads((out / "inputs.json").read_text())
    if A.sha(root / "validation.pt") != info["validation"]["sha256"] or A.sha(root / "bases.pt") != info["basis_sha256"]:
        raise ValueError("Development inputs changed")
    results = audit(args, stage, root, out, groups)
    results.update(families=sorted(set(groups)), seeds=list(A.SEEDS), job=os.environ.get("SLURM_JOB_ID"),
                   script=A.sha(Path(__file__)), stage=stage, version=args.version)
    dest = out / ("signal_"+stage+".json")
    if dest.exists():
        raise FileExistsError(dest)
    write_report(results["summary"], stage, args.version, out)
    dest.with_suffix(".tmp").write_text(json.dumps(results, allow_nan=False) + "\n")
    dest.with_suffix(".tmp").replace(dest)

