"""Post-fit development audit of the marginal value of one or two marked observations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.evaluate import acquisition_pusht as D
from scripts.evaluate.acquisition_pusht_signal import load_models
from scripts.train_scorer import acquisition_pusht as A


def audit_reader(d, swapped, b, reader, selected, count, valid, reference, ids):
    base, adapter, _, _ = reader
    table, calls = A.terminal_table(d, b, base, adapter)
    wrong, other_calls = A.terminal_table(swapped, b, base, adapter)
    if calls != other_calls or calls != valid.sum().item():
        raise ValueError("Missing terminal pairs")
    table, wrong = table.mean(-1).double(), wrong.mean(-1).double()
    rows = torch.arange(len(ids.flatten()))
    chosen = A.F.pair_id(selected[:, 0], selected[:, 1])
    if not valid[rows, chosen].all():
        raise ValueError("Invalid deployed pair")
    values = dict(selected=table[rows, chosen], best=table.masked_fill(~valid, torch.inf).amin(1))
    for k, src in (("selected", "own"), ("best", "hindsight")):
        torch.testing.assert_close(values[k], torch.tensor(reference[src], dtype=torch.double), atol=5e-5, rtol=0.)
    untouched = valid & (count == 0)
    torch.testing.assert_close(table[untouched], wrong[untouched], atol=5e-5, rtol=0.)
    values["bound"] = values["selected"] - values["best"]
    for k in range(3):
        group = valid & (count == k)
        n = group.sum(1)
        if not (n > 0).all():
            raise ValueError("Missing cue-count stratum")
        values[f"mse_{k}"] = (group * table).sum(1) / n
        values[f"swap_penalty_{k}"] = (group * (wrong-table)).sum(1) / n
        values[f"selected_{k}"] = group[rows, chosen].double()
    values["gain_first"] = values["mse_0"] - values["mse_1"]
    values["gain_second"] = values["mse_1"] - values["mse_2"]
    values["interaction"] = values["gain_second"] - values["gain_first"]
    return {k: x[ids].mean(1).numpy() for k, x in values.items()}


@torch.no_grad()
def audit(args, version, draws):
    root, folder = args.work / version, args.out / version
    groups = json.loads((root / "groups.json").read_text())
    ids = torch.tensor([[i for i, g in enumerate(groups) if g == f] for f in sorted(set(groups))])
    prior = json.loads((folder / "diagnostic.json").read_text())
    signature = json.loads((folder / "inputs.json").read_text())
    if ids.shape != (32, 3) or groups != prior["families"] or A.sha(root / "validation.pt") != signature["validation"]["sha256"]:
        raise ValueError("Development inputs changed")
    d, b = (A.load(root / file, "cpu") for file in ("validation.pt", "bases.pt"))
    _, marks, sibling, _ = D.pair_eval_inputs(args.source, version, groups, d, b)
    rows = torch.arange(len(groups))
    swapped = {**d, "p": d["p"].clone()}
    swapped["p"][rows[:, None], marks] = d["p"][sibling[:, None], marks]
    t = d["q"]
    if not torch.equal(A.context(d, rows, t), A.context(swapped, rows, t)):
        raise ValueError("Swap changed the recent inputs")
    i, j = A.F.pairs(int(t.max()) - A.R + 1, t.device)
    valid = j[None] <= t[:, None] - A.R
    count = sum((marks[..., None] == index).any(1).long() for index in (i, j))
    n, m = t - A.R + 1, marks.shape[1]
    for k, expected in enumerate(((n-m)*(n-m-1)//2, m*(n-m), torch.full_like(n, m*(m-1)//2))):
        if not torch.equal((valid & (count == k)).sum(1), expected):
            raise ValueError("Incomplete pair enumeration")
    samples = {"A4": [], "A6": []}
    for ix, seed in enumerate(A.SEEDS):
        models = load_models(root / f"reader_{seed}", folder, "initial", seed, d)
        for key, old in (("A4", "A4"), ("A6", "A6_restricted")):
            ref = prior["scores"][old]["terminal"][ix]
            sample = audit_reader(d, swapped, b, models[key], models["A4"][3], count, valid, ref, ids)
            samples[key].append(sample)
        print("verified", version, seed)
    results = {"families": sorted(set(groups))}
    for arm, data in samples.items():
        stats = {}
        for key in data[0]:
            arr = np.stack([x[key] for x in data])
            stats[key] = {**paired(arr, draws), "seed_by_family": arr.tolist()}
        results[arm] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    reports = {v: audit(args, v, draws) for v in ("v5b", "v5c")}
    lines = ["# How many marked frames can the reader use?", "",
             "Exploratory post-fit analysis on 32 reused development families. For each trajectory, uniformly average eligible pairs conditional on the number of marked frames. Both readers get exactly two slots. The numbers below are terminal standardized MSE averaged over +6 and +12. Lower is better. The cue count requires evaluation labels and cannot serve as a deployment rule.", "",
             "| Rendering | Reader | No marked frames | One | Two | Gain from first | Gain from second |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for variant, report in reports.items():
        for arm in ("A4", "A6"):
            x = report[arm]
            vals = [f"{x[f'mse_{k}']['diff']:.6f}" for k in range(3)]
            lines.append(" | ".join(["| "+variant, arm, *vals, uncertainty(x["gain_first"]), uncertainty(x["gain_second"])+" |"]))
    lines.extend(["", "Positive benefit means a drop in MSE after adding a marked frame and replacing an unmarked one. Pairs can differ in age and companion frame. The following intervention instead fixes both timestamps and changes only the marked image embeddings to the next sibling's at the same times. Positive swap penalty means the correct content helped. The zero-mark check must remain unchanged.", "",
                  "| Rendering | Reader | Swap penalty, one | Swap penalty, two | A4 choices with one | A4 choices with two | Selector improvement bound |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for variant, report in reports.items():
        for arm in ("A4", "A6"):
            x = report[arm]
            vals = [uncertainty(x[k]) for k in ("swap_penalty_1", "swap_penalty_2", "selected_1", "selected_2", "bound")]
            lines.append(" | ".join(["| "+variant, arm, *vals])+" |")
    lines.extend(["", "The bound is the original selector’s MSE minus the episode-wise hindsight minimum with that reader. Intervals use 20,000 paired family resamples conditional on the three fitted seeds. The paired contrasts are descriptive. [Seed and family estimates](cue_count.json) · [Code](../../scripts/evaluate/acquisition_pusht_cue_count.py)", ""])
    result = dict(job=os.environ.get("SLURM_JOB_ID"), seeds=list(A.SEEDS), draws=len(draws), datasets=reports)
    (args.out / "cue_count.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    (args.out / "cue_count.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
