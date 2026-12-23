"""Train a shared configuration on the inner split or refit the locked choice."""
import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.train_scorer import unified_retention as base


ROOT = Path("runs/unified_tuning_20261220")
CELLS = ["gate/validation", "motion/stats", "pusht/clean", "pusht/distractors", "fetch/pickup"]
DEV_SEEDS = [17, 29]
CONFIGS = [
    dict(name="_".join(filter(None, ("slow" if slow else "", "explore" if explore else "",
                                    "interact" if interaction else ""))) or "default",
         lr=.0005 if slow else .001, exploration=.06 if explore else 0., interaction=interaction)
    for interaction in (False, True) for explore in (False, True) for slow in (False, True)
]


class Actor(base.Actor):
    def __init__(self, dim, config):
        super().__init__(dim)
        self.interaction = config["interaction"]
        self.epsilon = 0.

    def forward(self, features, clock, pool):
        if self.interaction:
            age = (pool[:, -1:] - pool).float().log1p()/4
            time = clock[:, None].float().log1p().expand_as(age)/4
            z = self.embed(torch.cat((features, age.unsqueeze(-1), time.unsqueeze(-1)), dim=-1))
            mean = z.mean(1, keepdim=True)
            scores = self.score(torch.cat((z, mean + z * mean), dim=-1)).squeeze(-1)
        else:
            scores = super().forward(features, clock, pool)
        if self.epsilon == 0:
            return scores
        return torch.logaddexp(scores.log_softmax(-1) + math.log1p(-self.epsilon),
                               scores.new_tensor(math.log(self.epsilon / scores.size(1))))


def source_hashes(env):
    adapter = import_module("scripts.train_scorer.unified_" + env)
    files = (__file__, base.__file__, adapter.__file__, base.sampler.__file__, ROOT/"protocol.md")
    return {Path(p).name: base.digest(p) for p in files} | {
        "default_protocol.md": base.digest(base.RECORD/"protocol.md")}


def dev_split(data):
    ids = data.train_ids
    labels = data.groups[ids]
    groups = np.unique(labels.cpu().numpy())
    held = np.random.default_rng(190921).permutation(groups)[:len(groups)//4]
    mask = torch.isin(labels, torch.as_tensor(held.copy(), device=ids.device))
    assert mask.any() and (~mask).any()
    assert not torch.isin(ids, data.eval_ids).any()
    assert not torch.isin(labels, data.groups[data.eval_ids]).any()
    return ids[~mask], ids[mask]


def save(path, info):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


@torch.no_grad()
def held_loss(data, ids, logits):
    ids_all, losses = [], []
    for n, rows in base.batches(data, ids):
        weights = data.weights(n)
        active = set(weights.nonzero().flatten().tolist())
        risk = torch.zeros(len(rows))
        for i, (kept, _) in enumerate(base.sampler._walk(logits, rows, data.budget, n, None)):
            if i in active:
                risk += weights[i]*data.cost(rows, torch.full_like(rows, i), kept)
        ids_all.append(rows)
        losses.append(risk)
    all_rows = torch.cat(ids_all)
    np.testing.assert_array_equal(all_rows.sort().values.numpy(), ids.sort().values.numpy())
    units, inverse = np.unique(data.groups[all_rows].numpy(), return_inverse=True)
    inverse = inverse.reshape(-1)
    means = np.bincount(inverse, weights=torch.cat(losses).numpy()) / np.bincount(inverse)
    assert np.isfinite(means).all()
    return units.tolist(), means.tolist()


def train(data, ids, seed, config):
    actor_seed = base.SEEDS[seed]
    torch.manual_seed(actor_seed)
    example = data.features(ids[:2], torch.zeros_like(ids[:2]), torch.arange(3).expand(2, -1))
    assert data.budget == 2 and example.shape[:2] == (2, 3) and torch.isfinite(example).all()
    actor = Actor(example.size(-1), config)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=config["lr"], weight_decay=.0001)
    shuffle = torch.Generator().manual_seed(actor_seed + 1000)
    roll = torch.Generator().manual_seed(actor_seed + 2000)
    counts = dict(steps=0, decisions=0, visits=0, forecasts=0)

    def logits(rows, clock, pool):
        with torch.no_grad():
            features = data.features(rows, clock, pool)
        return actor(features, clock, pool)

    history, nonzero = [], 0
    started = perf_counter()
    for epoch in range(1, base.EPOCHS + 1):
        actor.epsilon = config["exploration"] * (base.EPOCHS - epoch) / (base.EPOCHS - 1)
        total, seen, nz = 0., 0, 0
        batches = base.batches(data, ids, shuffle)
        for n, rows in batches:
            optimizer.zero_grad(set_to_none=True)
            weights = data.weights(n)
            assert weights.shape == (n,) and abs(weights.sum().item()-1) < 1e-5 and weights[-1] > 0
            res = base.sampler.sampled_risk(logits, data.cost, rows, weights, budget=data.budget,
                                            paths=base.K, generator=roll)
            loss = res.loss.mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            nz += int(norm > 0)
            optimizer.step()
            counts["steps"] += 1
            counts["decisions"] += base.K * n * len(rows)
            counts["visits"] += res.sampled_queries
            counts["forecasts"] += res.forecasts
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
        assert seen == len(ids)
        nonzero += nz
        history.append(dict(epoch=epoch, loss=total/seen, seconds=perf_counter()-started,
                            gradient_nonzero_fraction=nz/len(batches), epsilon=actor.epsilon))
        if epoch in (1, 5, 10, 20, 30):
            print(config["name"], seed, history[-1], flush=True)
    assert actor.epsilon == 0.
    actor.eval()
    meta = dict(**counts, history=history, seconds=perf_counter()-started, seed=seed, actor_seed=actor_seed,
                parameters=sum(p.numel() for p in actor.parameters()), feature_dim=example.size(-1),
                gradient_nonzero_fraction=nonzero/counts["steps"], job=os.getenv("SLURM_JOB_ID"),
                config=config, epochs=base.EPOCHS, paths=base.K, width=base.WIDTH, batch_size=base.BATCH,
                budget=data.budget, ntrain=len(ids), device="cpu", machine="cpu", torch=torch.__version__,
                smoke=False, peak_bytes=None)
    return actor, logits, meta


def locked(env):
    path = ROOT/"selection.json"
    selection = json.loads(path.read_text())
    if (selection["protocol"] != base.digest(ROOT/"protocol.md") or
            selection["sources"][env] != source_hashes(env) or selection["config"] not in CONFIGS):
        raise ValueError("Changed code or configuration after the tuning lock")
    return selection["config"], base.digest(path)


def run(cell, seed, indices):
    env, variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_" + env)
    sources = source_hashes(env)
    if not indices:
        config, lock = locked(env)
    print("START", cell, seed, indices, sources, flush=True)
    data = adapter.load(variant, seed, torch.device("cpu"))
    fit, dev = dev_split(data)
    if indices:
        assert seed in DEV_SEEDS
        for i in indices:
            config = CONFIGS[i]
            out = ROOT/"dev"/cell/str(seed)/(config["name"]+".json")
            if out.exists():
                raise FileExistsError(out)
            actor, logits, meta = train(data, fit, seed, config)
            units, losses = held_loss(data, dev, logits)
            meta.update(cell=cell, fit_groups=data.groups[fit].unique(sorted=True).tolist(),
                        dev_groups=units, loss=float(np.mean(losses)), unit_loss=losses, sources=sources)
            save(out, meta)
            print("DEV", cell, seed, config["name"], meta["loss"], flush=True)
        return
    out = ROOT/"fits"/cell/str(seed)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    actor, logits, meta = train(data, data.train_ids, seed, config)
    meta.update(selection=lock, env=env, variant=variant, neval=len(data.eval_ids), sources=sources)
    evaluate(data, out, actor, logits, meta)


def evaluate(data, out, actor, logits, meta, checkpoint=None):
    out.mkdir(exist_ok=True, parents=True)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    scores = base.evaluate(data, logits, torch.Generator().manual_seed(meta["actor_seed"] + 3000))
    if checkpoint is None:
        torch.save(actor.state_dict(), out/"policy.pt")
    else:
        (out/"policy.pt").write_bytes(checkpoint.read_bytes())
        assert base.digest(out/"policy.pt") == meta["policy"]
    np.savez_compressed(out/"records.npz", **scores)
    meta.update(policy=base.digest(out/"policy.pt"), records=base.digest(out/"records.npz"),
                means={k: float(v.mean()) for k,v in scores.items()
                       if v.ndim == 1 and k not in ("row", "steps", "group")})
    save(out/"scores.json", meta)
    print("DONE", out, meta["means"], flush=True)


def replay(seed):
    from scripts.train_scorer import unified_gate as gate
    old = ROOT/"fits/gate/validation"/str(seed)
    meta = json.loads((old/"scores.json").read_text())
    config, lock = locked("gate")
    if (meta["selection"] != lock or meta["seed"] != seed or meta["config"] != config or
            meta["sources"] != source_hashes("gate") or meta["policy"] != base.digest(old/"policy.pt")):
        raise ValueError("Gate fit differs from selection lock")
    work = gate.paths()[1]
    ref = json.loads((work/"reference.json").read_text())
    assets = gate._assets(torch.device("cpu"))
    if (ref["holdout"] != base.digest(work/"manifest.json") or ref["adapter"] != base.digest(gate.__file__)
            or ref["seeds"][str(seed)]["predictor"] != assets.predictor_sha256[seed]):
        raise ValueError("Unmatched Gate holdout or world model")
    data = gate.Gate(assets, seed, gate._holdout(assets, tuple(gate.SPLITS)))
    actor = Actor(meta["feature_dim"], config)
    actor.load_state_dict(torch.load(old/"policy.pt", weights_only=True, map_location="cpu"))
    actor.eval().requires_grad_(False)
    meta.update(variant="both", training_variant="validation", evaluation_job=os.getenv("SLURM_JOB_ID"),
                validation_records=meta["records"], holdout=ref["holdout"], neval=len(data.eval_ids))
    evaluate(data, ROOT/"fits/gate/both"/str(seed), actor,
             lambda rows,t,pool: actor(data.features(rows,t,pool),t,pool), meta, old/"policy.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "fit", "replay"))
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("seed", type=int, choices=base.SEEDS)
    parser.add_argument("indices", nargs="*", type=int, choices=None)
    a = parser.parse_args()
    if a.stage == "replay":
        assert a.cell == CELLS[0] and not a.indices
        replay(a.seed)
    else:
        assert bool(a.indices) == (a.stage == "dev") and all(0 <= i < len(CONFIGS) for i in a.indices)
        run(a.cell, a.seed, a.indices)
