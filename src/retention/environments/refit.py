"""Check independently retrained policies against recorded, held-out commands."""
from pathlib import Path
import numpy as np

from . import fetch
from ..training import fit_networks, fit_values


def _compare(data, selected, reference, tag):
    measured = data.measure(selected)
    memory = np.take_along_axis(data.tokens, selected, 1)
    action = reference[tag + "_action"]
    wrong = int(np.count_nonzero(action != measured["action"]))
    slot_rows = int(np.count_nonzero((memory != reference[tag + "_memory"]).any(axis=1)))
    return {"success": float(measured["success"].mean()), "changed_commands": wrong,
            "changed_memories": slot_rows, "count": len(action)}


def values(root: Path, config):
    train = fetch.load(root, "train")
    test = fetch.load(root, "critic")
    with np.load(root / "critic.npz", allow_pickle=False) as reference:
        return {name: _compare(test, model.select(test.symbols), reference, name)
                for name, model in fit_values(train, config)}


def networks(root: Path, config, seed):
    import torch
    from ..methods import neural

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = fetch.load(root, "train")
    tests = {s: fetch.load(root, s) for s in ("neural", "critic")}
    inputs = {s: torch.from_numpy(d.features) for s, d in tests.items()}
    results = {}
    for arm, run in fit_networks(train, config, seed):
        tag = f"{arm}_{seed}"
        for split, data in tests.items():
            with np.load(root / f"{split}.npz", allow_pickle=False) as reference:
                selected = neural.greedy(run.policy, inputs[split]).numpy()
                results[f"{split}/{tag}"] = _compare(data, selected, reference, tag)
    return results


def actor_critic(root, config, seed, *, replay=False):
    """Compare every held-out decision with the archived actor for this seed."""
    import torch
    from . import actor
    from ..methods import actor_critic as ac
    from .paper import checked, manifest

    torch.set_num_threads(1)
    bundle = root.parent / "paper"
    tag = f"fetch-pickup-{seed}"
    entry = manifest(bundle)[tag]
    if replay:
        model = ac.load(checked(bundle / (tag + "-actor.npz"), entry["actor"]))
        work = {}
    else:
        training = actor.physical(fetch.load(root, "train"))
        run = actor.train(training, config, seed)
        model = run.actor
        work = dict(decisions=run.decisions, requests=run.requests, forecasts=run.forecasts)
    test = fetch.load(root, "critic")
    data = actor.ArrayStream(test.features, 2)
    kept = model.select(data, data.rows).numpy()
    scores = test.measure(kept)
    with np.load(checked(bundle / (tag + ".npz"), entry["rows"]), allow_pickle=False) as ref:
        return {tag: {**work, "success": float(scores["success"].mean()), "count": len(kept),
                      "changed_memories": int((kept != ref["transfer_kept"]).any(1).sum()),
                      "changed_commands": int((scores["action"] != ref["transfer_command"]).sum()),
                      "changed_outcomes": int((scores["success"] != ref["transfer_success"]).sum())}}
