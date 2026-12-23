"""Replay the saved actors from raw probe inputs and check all deployment records."""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import backward_actor as bw, kernel_actor as ka
from scripts.train_scorer import unified_fetch, unified_retention as base, unified_tuned


def load_actor(root, seed, data):
    name = root.name
    folder = root / "fits" / name / str(seed)
    lock = json.loads((root / "selection.json").read_text())
    meta = json.loads((folder / "scores.json").read_text())
    assert meta["seed"] == seed and meta["actor_seed"] == base.SEEDS[seed]
    assert meta["train_units"] == data.groups[data.train_ids].unique().tolist()
    assert meta["name"] == name and meta["budget"] == data.budget
    assert meta["config"] == lock["config"]
    assert meta["policy"] == base.digest(folder / "policy.pt")
    assert meta["records"] == base.digest(folder / "records.npz")
    state = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    steps = int(data.steps[data.train_ids].max())
    actor = bw.Policy(meta["feature_dim"], steps, meta["config"]["extra"], meta["actor_seed"])
    if name == "kernel":
        paths = (ka.__file__, bw.__file__, unified_fetch.__file__, base.__file__,
                 unified_tuned.__file__, base.sampler.__file__, root / "protocol.md")
        assert meta["sources"] == lock["sources"] == {Path(p).name:base.digest(p) for p in paths}
        assert lock["config"] == ka.CONFIGS[lock["index"]]
        points = ka.anchors(data, data.train_ids, meta["actor_seed"])
        assert torch.equal(points, state["encoder.landmarks"])
        actor = ka.Actor(ka.Encoder(points, meta["config"]["scale"]), actor)
    else:
        assert meta["protocol"] == lock["protocol"] == base.digest(root / "protocol.md")
        assert meta["code"] == lock["code"] == base.digest(bw.__file__)
        assert lock["config"] == bw.CONFIGS[lock["index"]]
    actor.load_state_dict(state, strict=True)
    return actor.eval(), folder


@torch.no_grad()
def replay(root, seed, data):
    actor, folder = load_actor(root, seed, data)
    def score(rows, t, pool):
        return actor(data.features(rows, t, pool), t, pool)

    parts = []
    for steps, rows in base.batches(data, data.eval_ids):
        kept = base.sampler.greedy_memory(score, rows, budget=data.budget, steps=steps)
        out = data.metrics(rows, torch.full_like(rows, steps-1), kept)
        parts.append(dict(row=rows, group=data.groups[rows], kept=kept, **out))
    actual = {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
    order = np.argsort(actual["row"])
    with np.load(folder / "records.npz", allow_pickle=False) as saved:
        for k, v in actual.items():
            np.testing.assert_array_equal(v[order], saved[k])
    np.testing.assert_array_equal(actual["row"][order], data.eval_ids.numpy())
    np.testing.assert_array_equal(actual["group"][order], np.repeat(np.arange(64), 128))
    print("Verified", root.name, seed, len(order), flush=True)
    return actual["success"][order].astype(float).reshape(64, 128).mean(1)


def main():
    data = unified_fetch.load("pickup", 17, torch.device("cpu"))
    rates = {}
    lines = ["# Deployment replay on modified FetchSlide", "",
             "All six saved actors reproduced every retained pair, command, role indicator "
             "and outcome on 8,192 inventories per fit. Each replay started with the recorded "
             "probe stream and used the frozen planner. The same archived outcomes are reused.", "",
             "| Actor | Seed 17 | Seed 29 | Seed 43 | Mean success (%) |",
             "|---|---:|---:|---:|---:|"]
    for root in (bw.ROOT, ka.ROOT):
        scores = np.stack([replay(root, seed, data) for seed in base.SEEDS]) * 100
        rates[root.name] = scores.mean(0)
        vals = [*scores.mean(1), scores.mean()]
        lines.append("| " + root.name + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    delta = rates["kernel"] - rates["backward"]
    draws = np.random.default_rng(190920).integers(64, size=(20000, 64))
    lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
    lines += ["", f"Kernel minus backward gives {delta.mean():+.2f} percentage points "
              f"[{lo:+.2f}, {hi:+.2f}]. This pointwise 95% interval resamples 64 setups "
              "jointly 20,000 times, conditional on the fitted actors and previous model selection."]
    (bw.ROOT.parent / "replay.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
