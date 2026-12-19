"""Isolate A6 adapter updates on fixed and selector-generated histories."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import torch

from scripts.evaluate import acquisition_pusht_content as check
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_rounds as rounds
from scripts.train_scorer import acquisition_pusht_transfer as transfer


def greedy_policy(actor):
    def deterministic(x):
        scores = actor(x)
        chosen = scores.argmax(-1, keepdim=True)
        return torch.full_like(scores, -torch.inf).scatter_(-1, chosen, 0.)
    return deterministic


@torch.no_grad()
def assess(d, b, base, models, empty, actor, donors, reference):
    rows = torch.arange(len(d["q"]))
    q = d["q"]
    context = A.context(d, rows, q)
    check.verify_inputs(d, context, donors)
    recent = base(context)
    pair = A.streaming(d, rows, actor)
    assert torch.equal(pair, torch.as_tensor(reference["kept"]["own"]))
    valid = torch.ones_like(pair, dtype=torch.bool)
    hidden, mask = A.slot_indices(q, "empty")
    fifo = A.slot_indices(q, "fifo")[0]
    rng = torch.Generator().manual_seed(20261213)
    random = torch.stack([torch.randperm(int(t)-A.R+1, generator=rng)[:2].sort().values for t in q])
    def loss(v):
        return ((v @ b["basis"].T + b["offset"]) - d["target"]).square().mean(-1)
    result = {"A0": loss(recent), "A-empty": loss(recent+empty(context, A.slots(d, rows, q, hidden, mask), mask))}
    for arm, adapter in models.items():
        def predict(indices, visible=valid, source=rows):
            return loss(recent + adapter(context, A.slots(d, source, q, indices, visible), visible))
        result[arm] = predict(pair)
        result[arm + "_masked"] = predict(hidden, mask)
        result[arm + "_fifo"] = predict(fifo)
        result[arm + "_random"] = predict(random)
        result[arm + "_sibling"] = torch.stack([predict(pair, source=who) for who in donors]).mean(0)
    for k, key in (("C0", "own"), ("A0", "A0"), ("A-empty", "A-empty")):
        torch.testing.assert_close(result[k], torch.as_tensor(reference["mse"][key]), rtol=0, atol=5.e-5)
    return dict(errors={k: v.tolist() for k, v in result.items()}, slots=pair.tolist())


def main(work, out):
    fitting = True
    def guard(event, args):
        if fitting:
            rounds.guard(event, args)
        else:
            check.guard(event, args)
    sys.addaudithook(guard)
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    seed = list(A.SEEDS)[task // 2]
    variant = ("v5b", "v5c")[task % 2]
    root = work / transfer.SOURCE / variant
    old = work / "acquisition_transfer_20261212_retry1" / variant / f"reader_{seed}"
    dest = work / out.name / f"{variant}-{seed}" / os.environ["SLURM_JOB_ID"]
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    (base, adapter), initial = transfer.restore(root, seed, device)
    original = json.loads((old / "fit.json").read_text())
    assert original["origin"] == initial["checkpoint_sha256"]
    assert original["seed"] == seed and original["selector"]["seed"] == A.SEEDS[seed]
    assert original["train_sha256"] == initial["inputs"] and original["bases_sha256"] == initial["bases"]
    actor = check.scorer(old / "selector.pt", original["checkpoints"]["selector.pt"])
    empty = A.Reader(True)
    empty.load_state_dict(A.load(root / f"reader_{seed}/reader.pt", device)["empty"])
    empty.eval().requires_grad_(False)
    d, b = A.read_train(root / "train.pt", device), A.load(root / "bases.pt", device)
    early = A.load(root / "early.pt", device)
    assert set(early) == {"y", "squared"} and len(d["q"]) == 2880
    d.update({"early_" + k: v for k, v in early.items()})
    greedy = greedy_policy(actor)
    trace = rounds.paired_trace(d, greedy, torch.Generator().manual_seed(seed))
    for clock, offset in enumerate((-20, 0)):
        assert torch.equal(trace[:, clock], A.streaming(dict(d, q=d["q"]+offset), torch.arange(2880), actor))
    models, info = {"C0": adapter}, {}
    frozen = [p.detach().clone() for m in (base, actor, adapter) for p in m.parameters()]
    for name, policy, fixed in (("fixed", actor, True), ("sampled", actor, False), ("greedy", greedy, False)):
        current = deepcopy(adapter)
        fit = rounds.update_reader(d, b, base, current, policy, fixed, seed+20261213)
        assert fit["updates"] == 450 and fit["adapter_calls"] == 57600
        models[name] = current
        weights = dest / (name + ".pt")
        A.F.atomic_save(current.state_dict(), weights)
        info[name] = dict(fit, sha256=A.sha(weights))
        print(name, fit["seconds"], fit["losses"][-1])
    after = [p for m in (base, actor, adapter) for p in m.parameters()]
    assert all(torch.equal(x, y) for x, y in zip(frozen, after, strict=True))
    fitting = False
    ref = json.loads((out.parent / "acquisition_transfer_20261212" / variant / f"transfer_{seed}.json").read_text())
    assert original == ref["fit"] and A.sha(root / "validation.pt") == ref["validation_sha256"]
    groups = json.loads((root / "groups.json").read_text())
    assert groups == ref["families"] and len(groups) == 96
    _, donors = check.sibling_indices(groups)
    data = A.load(root / "validation.pt", device)
    result = dict(seed=seed, selector_seed=A.SEEDS[seed], variant=variant, groups=groups, training=info,
                  job=os.environ["SLURM_JOB_ID"], selector=original["checkpoints"]["selector.pt"],
                  weights=initial["checkpoint_sha256"]["reader.pt"], early=A.sha(root / "early.pt"),
                  source=A.sha(Path(__file__)), plan=A.sha(out / "protocol.md"), torch=str(torch.__version__))
    for clock, offset in (("terminal", 0), ("control", -20)):
        target = data["target_control" if offset else "target"]
        result[clock] = assess(dict(data, q=data["q"]+offset, target=target), b, base, models, empty, actor, donors, ref[clock])
    with (out / f"{variant}-{seed}.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("verified", variant, seed)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
