"""Paired supervision-by-adaptation experiment on existing training histories."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.train_scorer.acquisition_adaptation import A, check, transfer, rounds, greedy_policy


class Masked(A.Reader):
    def forward(self, ctx, mem, mask):
        return super().forward(ctx, torch.zeros_like(mem), torch.zeros_like(mask))


@torch.no_grad()
def panel(d, b, base, models, actors, donors, ref, other, previous):
    rows = torch.arange(len(d["q"]))
    q = d["q"]
    context = A.context(d, rows, q)
    check.verify_inputs(d, context, donors)
    recent = base(context)
    def mse(x):
        return (x @ b["basis"].T + b["offset"] - d["target"]).square().mean(-1)
    scores = {"A0": mse(recent)}
    paths = {k: A.streaming(d, rows, a) for k, a in actors.items()}
    assert torch.equal(paths["obs"], torch.as_tensor(ref["kept"]["own"]))
    assert torch.equal(paths["imit"], torch.as_tensor(other["kept"]))
    for key, model in models.items():
        idx, mask = A.slot_indices(q, "empty")
        def loss(ids, valid, source=rows):
            return mse(recent + model(context, A.slots(d, source, q, ids, valid), valid))
        scores[key + "_empty"] = loss(idx, mask)
        if isinstance(model, Masked):
            continue
        for target, pair in paths.items():
            valid = torch.ones_like(pair, dtype=torch.bool)
            name = key + "_" + target
            scores[name] = loss(pair, valid)
            scores[name + "_swap"] = torch.stack([loss(pair, valid, src) for src in donors]).mean(0)
    for name, values in [("orig_obs", ref["mse"]["own"]), ("orig_imit", other["mse"]["imitation"]),
                         ("A0", ref["mse"]["A0"])]:
        torch.testing.assert_close(scores[name], torch.as_tensor(values), rtol=0, atol=5.e-5)
    drift = {k: (scores[k]-torch.as_tensor(previous["errors"][v])).abs().max().item()
             for k, v in (("obs_obs", "greedy"), ("fixed_obs", "fixed"))}
    return dict(errors={k: v.tolist() for k, v in scores.items()}, repeat_max_abs=drift)


def main(work, out):
    fitting = True
    def guard(event, args):
        (rounds.guard if fitting else check.guard)(event, args)
    sys.addaudithook(guard)
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    seed = list(A.SEEDS)[task // 2]
    variant = ("v5b", "v5c")[task % 2]
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    root = work / transfer.SOURCE / variant
    matched = (variant, seed) in (("v5b", 17), ("v5c", 43))
    imstudy = "acquisition_imitation_20261212" + ("_matched" if matched else "")
    paths = {"obs": "acquisition_transfer_20261212_retry1", "imit": imstudy}
    dest = work / out.name / f"{variant}-{seed}" / os.environ["SLURM_JOB_ID"]
    dest.mkdir(parents=True, exist_ok=False)
    (base, adapter), src = transfer.restore(root, seed, device)
    actors, fits = {}, {}
    for name, path in paths.items():
        folder = work / path / variant / f"reader_{seed}"
        f = fits[name] = json.loads((folder / "fit.json").read_text())
        assert f["seed"] == seed and f["selector"]["seed"] == A.SEEDS[seed] and f["selector"]["updates"] == 1350
        assert f["origin"] == src["checkpoint_sha256"] and f["train_sha256"] == src["inputs"]
        assert f["bases_sha256"] == src["bases"]
        actors[name] = check.scorer(folder / "selector.pt", f["checkpoints"]["selector.pt"])
    for key in ("core", "gpu", "torch"):
        assert fits["obs"][key] == fits["imit"][key]
    d = A.read_train(root / "train.pt", device)
    b = A.load(root / "bases.pt", device)
    early = A.load(root / "early.pt", device)
    assert set(early) == {"y", "squared"} and len(d["q"]) == 2880
    d.update({"early_" + k: v for k, v in early.items()})
    empty = A.load(root / f"reader_{seed}/reader.pt", device)["empty"]
    models, info = {"orig": adapter}, {}
    for name in ("obs", "imit", "fixed", "zero", "empty"):
        fixed = name not in actors
        policy = greedy_policy(actors[name]) if not fixed else actors["obs"]
        if name in ("empty", "zero"):
            new = Masked(True)
            new.load_state_dict(empty if name == "empty" else adapter.state_dict())
        else:
            new = deepcopy(adapter)
        if not fixed:
            trace = rounds.paired_trace(d, policy, torch.Generator().manual_seed(seed))
            for i, offset in enumerate((-20, 0)):
                assert torch.equal(trace[:, i], A.streaming(dict(d, q=d["q"]+offset), torch.arange(2880), actors[name]))
        fit = rounds.update_reader(d, b, base, new, policy, fixed, seed+20261213)
        assert fit["updates"] == 450 and fit["adapter_calls"] == 57600
        models[name] = new
        weights = dest / f"{name}.pt"
        A.F.atomic_save(new.state_dict(), weights)
        info[name] = dict(fit, sha256=A.sha(weights))
        print(name, fit["seconds"])
    fitting = False
    paired = out.parent / "acquisition_transfer_20261212" / variant / f"transfer_{seed}.json"
    ref = json.loads(paired.read_text())
    other = json.loads((out.parent / imstudy / variant / f"imitation_{seed}.json").read_text())
    assert other["paired_sha256"] == A.sha(paired)
    assert ref["fit"] == fits["obs"] and other["fit"] == fits["imit"]
    assert other["validation_sha256"] == ref["validation_sha256"] == A.sha(root / "validation.pt")
    prev = json.loads((out.parent / "acquisition_adaptation_20261213" / f"{variant}-{seed}.json").read_text())
    groups = ref["families"]
    assert groups == other["families"] == prev["groups"] and len(groups) == 96
    _, donors = check.sibling_indices(groups)
    val = A.load(root / "validation.pt", device)
    result = dict(seed=seed, selector_seed=A.SEEDS[seed], variant=variant, groups=groups, training=info,
                  job=os.environ["SLURM_JOB_ID"], selectors={k:f["checkpoints"]["selector.pt"] for k,f in fits.items()},
                  source=A.sha(Path(__file__)), plan=A.sha(out / "protocol.md"), torch=str(torch.__version__))
    for clock, offset in (("terminal", 0), ("control", -20)):
        target = val["target_control" if offset else "target"]
        result[clock] = panel(dict(val, q=val["q"]+offset, target=target), b, base, models, actors,
                              donors, ref[clock], other[clock], prev[clock])
        print(clock, result[clock]["repeat_max_abs"])
    with (out / f"{variant}-{seed}.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("verified", variant, seed)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
