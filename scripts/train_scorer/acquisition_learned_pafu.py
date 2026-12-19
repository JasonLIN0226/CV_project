"""Project PaFu-KV adaptations on ordinary PushT features, with a training-only attention model."""
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from bounded_memory.environments.pusht import other_baselines as O
from bounded_memory.environments.gate import protocol
from bounded_memory.methods.deletion_cost import retention
from bounded_memory.predictors import dynamics
from scripts.prepare_data import acquisition_learned as prep
from scripts.train_scorer import acquisition_pusht as A

ARMS = {"pafu_write": O.pafu, "pafu_rescore": O.pafu_repo}


def sources():
    return [m.__file__ for m in (O, O.pafu, O.pafu_repo, protocol, dynamics, retention, prep)]


def views(d, extra=None):
    result = []
    for r, t in enumerate(d["q"].tolist()):
        p = d["p"][r, :t+1].numpy().copy()
        if extra is not None:
            p = np.concatenate([p, extra[r].numpy()])
        result.append(O._PaFuEpisode(str(r), str(r), t, p, d["actions"][r, :t].numpy().copy()))
    return result


def teacher(d, seed):
    """Supply preprojected A6 residuals directly to the original teacher fitter."""
    if (O.P.RANK, O.P.HORIZONS, O.P.B, O.P.R) != (A.RANK, A.HORIZONS, 2, A.R):
        raise ValueError("Incompatible auxiliary attention model")
    observations, targets, episodes = {}, {}, []
    for r, t in enumerate(d["q"].tolist()):
        key = str(r)
        episodes.append(dict(split="train", id=key, query_frame=t, actions=d["actions"][r].numpy()))
        observations[key] = d["p"][r, :t+1].numpy()
        z = np.zeros((t+max(A.HORIZONS)+1, A.RANK), np.float32)
        z[t+np.asarray(A.HORIZONS)] = d["y"][r].numpy()
        targets[key] = z
    batcher = SimpleNamespace(p=observations, std=targets)
    basis = dict(target_mean=np.zeros((2, A.RANK), np.float32), out_basis=np.eye(A.RANK, dtype=np.float32))
    _, projected = O._teacher_data(episodes, batcher, basis, "cpu")
    torch.testing.assert_close(projected, d["y"], atol=0., rtol=0.)
    return O._train_attention_teacher(episodes, batcher, basis, seed, "cpu")


def train(refs):
    v, seed, d, folder = refs.version, refs.actor, refs.d, refs.folder
    packed = refs.args.work / refs.args.out.name / v / "teacher_frames.pt"
    receipt = json.loads((refs.args.out / v / "teacher_frames.json").read_text())
    if (receipt["version"] != v or receipt["split"] != "train" or receipt["train"] != refs.signature["train"]
            or receipt["basis"] != refs.signature["basis"] or receipt["code"] != A.sha(Path(prep.__file__))
            or receipt["sha256"] != A.sha(packed)):
        raise ValueError("Mismatched salience labels")
    start = monotonic()
    aux = teacher(d, seed)
    elapsed = monotonic()-start
    file = folder / "auxiliary.pt"
    A.F.atomic_save(aux.state_dict(), file)
    meta = dict(seconds=elapsed, parameters=A.count(aux), updates=120*45, examples=120*2880,
                sha256=A.sha(file), frames=receipt)
    extra = A.load(packed, "cpu")
    if extra.shape != (2880, 6, A.RANK) or not torch.isfinite(extra).all():
        raise ValueError("Invalid teacher query projections")
    episodes = views(d, extra)
    arms = {}
    for key, module in ARMS.items():
        stamp = monotonic()
        model, log = module.train(aux, episodes, seed, "cpu")
        elapsed = monotonic()-stamp
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite trained student")
        file = folder / (key+".pt")
        A.F.atomic_save(model.state_dict(), file)
        info = dict(seconds=elapsed, parameters=A.count(model), sha256=A.sha(file), training=log,
                    updates=1000 if key == "pafu_write" else 100, score_bytes=8 if key == "pafu_write" else 0,
                    attention_probes=sum(e.q+7 for e in episodes) if key == "pafu_write" else None)
        arms[key] = info
        print("Fitted", key, info)
    return dict(arms=arms, teacher=meta)


@torch.inference_mode()
def replay(key, model, episode):
    mem, scores, pairs = [], {}, []
    for t in range(A.R, episode.q+1):
        k = t - A.R
        pool = mem + [k]
        if key == "pafu_write":
            x = O.pafu.write_features(episode, k)
            scores[k] = float(model(torch.from_numpy(x)[None])[0])
        elif len(pool) == 3:
            x = O.pafu_repo._inputs(episode, pool, t)
            probs = model(torch.from_numpy(np.array(x))).softmax(-1).tolist()
            scores = dict(zip(pool, probs))
        if len(pool) == 3:
            discard = min(pool, key=lambda item: (scores[item], item))
            pool.remove(discard)
            del scores[discard]
            pairs.append(pool)
        mem = pool
    return pairs


@torch.inference_mode()
def evaluate(folder, fit, d, costs):
    samples = views(d)
    result = {}
    for key, module in ARMS.items():
        model = O.pafu.SalienceHead(3*A.RANK) if key == "pafu_write" else O.pafu_repo.SalienceStudent(5*A.RANK+1)
        model.load_state_dict(A.load(folder / (key+".pt"), "cpu"))
        model.eval()
        stamp = monotonic()
        traces = [replay(key, model, e) for e in samples]
        elapsed = monotonic()-stamp
        selected = [trace[-1] for trace in traces]
        native = module.select(model, samples, "cpu") if key == "pafu_write" else module.select(model, samples)
        if selected != native:
            raise ValueError("PaFu streaming differs from project implementation")
        terminal, early = [], []
        for r, trace in enumerate(traces):
            losses = [float(costs[t][r, A.F.pair_id(i, j)])
                      for t, (i, j) in enumerate(trace, A.F.FIRST)]
            terminal.append(losses[-1])
            early.append(float(np.mean(losses[:-1])))
        result[key] = dict(terminal=terminal, early=early, mixed=np.mean([terminal, early], 0).tolist(),
                           kept=selected, replay_seconds=elapsed)
    return result
