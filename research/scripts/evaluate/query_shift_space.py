"""Apply the pinned SPACE controller and streaming rules to a frozen PushT world model."""
from dataclasses import asdict
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from bounded_memory.evaluation.heuristics.gate import update
from bounded_memory.evaluation.heuristics.weaver import weaver_sparse
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import query_shift_common as Q

ARCHIVE = Path(os.environ.get("PUSHT_ARCHIVE_REPO", Path(__file__).resolve().parents[2])) / "build/space_dependencies/space-5a073bc.zip"
sys.path.insert(0, str(ARCHIVE / "src"))
from scripts.evaluate import space_pusht as S


def held_context(d, rows, t):
    """Supply only past commands when approximating an unknown future plan."""
    recent = t[:, None] + torch.arange(1-A.R, 1, device=t.device)
    obs = torch.cat((A.select(d["p"], rows, recent), A.actions(d, rows, recent)), -1)
    held = d["actions"][rows, t-1].repeat(1, max(A.HORIZONS))
    return torch.cat((obs.flatten(1), held), 1)


class Stream:
    """Split-local inputs to SPACE. Never expose outcome tensors to the controller."""
    def __init__(self, d, base, adapter, split, hold=False):
        if split not in ("train", "validation"):
            raise ValueError(split)
        if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (base, adapter)):
            raise ValueError("Expected a frozen world model")
        self.d = {k: d[k] for k in ("p", "actions")}
        self.q = d["q"].cpu().numpy()
        self.device = d["q"].device
        self.base, self.adapter = base, adapter
        self.hold = hold
        if split == "train":
            self.train = np.arange(len(self.q))
        else:
            self.val = np.arange(len(self.q))

    def obs(self, rows, idx, t):
        if np.any(idx < 0) or np.any(idx > np.broadcast_to(t, rows.shape)[:, None]):
            raise IndexError("Noncausal feature")
        return self.d["p"][rows[:, None], idx].cpu().numpy()

    def predict(self, rows, t, pairs):
        shape = pairs.shape[:-1]
        idx = pairs.reshape(-1, 2)
        n = len(idx)//len(rows)
        clocks = np.repeat(np.broadcast_to(t, rows.shape), n)
        rr = np.repeat(rows, n)
        if (np.any(clocks < S.FIRST) or np.any(clocks > self.q[rr])
                or np.any(idx[:, 0] >= idx[:, 1]) or np.any(idx[:, 0] < 0)
                or np.any(idx[:, 1] > clocks - A.R)):
            raise IndexError("Illegal memory")
        rr, tt, idx = (torch.as_tensor(x, device=self.device) for x in (rr, clocks, idx))
        ctx = (held_context if self.hold else A.context)(self.d, rr, tt)
        mask = torch.ones_like(idx, dtype=torch.bool)
        pred = self.base(ctx) + self.adapter(ctx, A.slots(self.d, rr, tt, idx, mask), mask)
        return pred.reshape(*shape, len(A.HORIZONS), A.RANK).cpu().numpy()


def fit_bank(source, labels, b, dest):
    """Recompute the two official continuations on training data, with common draws."""
    started = perf_counter()
    rev = S.verify_dependency()
    rows, times, pool, basis, calls = S.train_paths(source)
    if not np.isin(rows, source.train).all() or np.any(times+S.R-1 > source.q[rows]):
        raise ValueError("Invalid training anchors")
    rr = torch.as_tensor(rows, device=source.device)

    def cost(t, pred):
        tt = torch.as_tensor(t, device=source.device)
        coeff = torch.as_tensor(pred, device=source.device)
        return A.mse(coeff, labels["y"][rr, tt, None], labels["squared"][rr, tt, None], b).mean(-1).cpu()

    pred = source.predict(rows, times, pool[:, S.KEEP])
    immediate = cost(times, pred)
    data = S.features(source, rows, times, pool, pred)
    calls += len(rows)*3
    clocks = range(S.FIRST, int(source.q.max())+1)
    ix = np.arange(len(rows))
    indices, scales, targets = {}, {}, {}
    for mode in (("paper",) if source.hold else ("paper", "code")):
        choices = S.draws(rows, clocks, S.REFERENCE, mode)
        if mode == "paper":
            fallback = torch.from_numpy(choices[ix, times-S.FIRST])
        pairs = pool[:, S.KEEP]
        losses = [immediate]
        for j in range(1, S.R):
            t = times+j
            drop = choices[ix, t-S.FIRST]
            memory = S.pool_at(pairs, t[:, None])
            pairs = np.take_along_axis(memory, S.KEEP[drop][:, None, :], axis=2)
            losses.append(cost(t, source.predict(rows, t, pairs)))
            calls += len(rows)*3
        y, near, far = S.standardized_relative_targets(immediate, torch.stack(losses).mean(0), fallback)
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite SPACE targets")
        targets[mode], scales[mode] = y, [near, far]
        indices[mode] = S.Index(S.UtilityBank(data, y))
    A.F.atomic_save(dict(features=data, targets=targets, basis=asdict(basis),
                         rows=rows.tolist(), times=times.tolist(), pool=pool.tolist()), dest)
    size = sum(x.numel()*x.element_size() for x in
               (indices["paper"].actions, indices["paper"].states, targets["paper"], basis.basis))
    meta = dict(revision=rev, split="train", states=len(rows), bytes_per_bank=size,
                sha256=A.sha(dest), scales=scales, train_calls=calls, train_s=perf_counter()-started,
                forecasts="hold last command" if source.hold else "supplied plan",
                persistent_state="64-float prototype, two histories of up to 32 scalars and counters")
    return basis, indices, meta


def choose(source, indices, basis, seed):
    """All writes precede retrospective forecasting metrics."""
    paths, details = {}, {}
    arms = ("reservoir", "space_paper") if source.hold else ("reservoir", "space_paper", "space_code", "space_short")
    for arm in arms:
        which, warmup = S.ARMS[arm]
        path, info = S.deploy(source, seed, indices.get(which), basis, warmup)
        if which and not np.array_equal(path[:, :warmup], paths["reservoir"][:, :warmup]):
            raise ValueError("SPACE override before warmup")
        info["ms_per_write"] = info["runtime_s"]*1000/info["decisions"]
        paths[arm], details[arm] = path, info
    return paths, details


def rules(source, labels, b):
    """Score surprise only after its +6 observation arrives, using a held command."""
    names = ("visual_diversity", "temporal_buckets", "weaver_sparse", "prediction_surprise")
    q, horizon = source.q, A.HORIZONS[0]
    clocks = range(S.FIRST, int(q.max())+1)
    paths = {k: np.full((len(q), len(clocks), 2), -1, np.int64) for k in names}
    kept = {k: [[0, 1] for _ in q] for k in names}
    values = [{} for _ in q]
    p = source.d["p"].cpu().numpy()
    pending, calls = {}, 0
    for j, t in enumerate(clocks):
        if t in pending:
            rows, coeff = pending.pop(t)
            origin = t-horizon
            surprise = A.mse(coeff, labels["y"][rows, origin, 0], labels["squared"][rows, origin, 0], b)
            for i, val in zip(rows.tolist(), surprise.tolist()):
                values[i][t] = val
        issuing = np.flatnonzero(t+horizon <= q-A.R)
        if len(issuing):
            rows = torch.as_tensor(issuing, device=source.device)
            tt = torch.full_like(rows, t)
            ctx = held_context(source.d, rows, tt)
            idx, mask = A.slot_indices(tt, "empty")
            mem = A.slots(source.d, rows, tt, idx, mask)
            pred = source.base(ctx) + source.adapter(ctx, mem, mask)
            pending[t+horizon] = (rows, pred[:, 0].clone())
            calls += len(rows)
        arrival = t-A.R
        sparse = weaver_sparse(range(arrival+1))
        for i in np.flatnonzero(q >= t):
            paths["weaver_sparse"][i, j, :len(sparse)] = sparse
            for key in ("visual_diversity", "temporal_buckets", "prediction_surprise"):
                previous = kept[key][i]
                pool = previous+[arrival]
                vectors = {u: p[i, u] for u in pool} if key == "visual_diversity" else {}
                scores = {u: values[i].get(u, -np.inf) for u in pool} if key == "prediction_surprise" else {}
                kept[key][i] = update(key, previous, arrival, t, A.R, vectors, p[i, t], scores, None)
                paths[key][i, j] = kept[key][i]
            values[i] = {u: v for u, v in values[i].items() if u > arrival or u in kept["prediction_surprise"][i]}
    if pending:
        raise ValueError("Unresolved forecasts")
    details = dict(weaver_sparse=dict(stride=5, phase=0, single_slot_before_clock=A.R+5),
                   prediction_surprise=dict(forecasts=calls, horizon=horizon, first_issued=S.FIRST,
                                            plan="hold last command", slots="masked"))
    return paths, details


def score(source, labels, b, path):
    """Use the supplied action plan for scoring every path, including held-command writes."""
    q = source.q
    valid = np.arange(path.shape[1])[None, :] <= (q-S.FIRST)[:, None]
    if not np.array_equal(path[:, :, 0] >= 0, valid):
        raise ValueError("Incomplete validation path")
    i, j = np.where(valid)
    t, pair = S.FIRST+j, path[i, j]
    previous = path[i, np.maximum(j-1, 0)].copy()
    previous[j == 0] = [0, 1]
    legal = np.concatenate([previous, (t-A.R)[:, None]], 1)
    if (np.any((pair[:, 1] >= 0) & (pair[:, 0] >= pair[:, 1]))
            or not ((pair[:, :, None] == legal[:, None]).any(-1) | (pair == -1)).all()):
        raise ValueError("Illegal historical access")
    rows, tt, idx = (torch.as_tensor(x, device=source.device) for x in (i, t, pair))
    mask = idx >= 0
    ctx = A.context(source.d, rows, tt)
    mem = A.slots(source.d, rows, tt, idx.clamp_min(0), mask)
    pred = source.base(ctx) + source.adapter(ctx, mem, mask)
    errors = A.mse(pred, labels["y"][rows, tt], labels["squared"][rows, tt], b).cpu().numpy()
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Bad validation forecast")
    last = t == q[i]
    early = np.zeros((len(q), 2), np.float64)
    np.add.at(early, i[~last], errors[~last])
    early /= (q-S.FIRST)[:, None]
    metrics = {}
    for name, array in (("early", early), ("terminal", errors[last].astype(np.float64))):
        metrics[name] = array.mean(-1).tolist()
        for h, horizon in enumerate(A.HORIZONS):
            metrics[f"{name}_{horizon}"] = array[:, h].tolist()
    return metrics


@torch.inference_mode()
def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = perf_counter()
    sys.addaudithook(A.block_private)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    train, targets, b, base, adapter, actor, folder = Q.load(args, "train", device)
    if len(train["q"]) != 2880 or A.HORIZONS != (6, 12) or A.RANK != 128 or A.R != 4:
        raise ValueError("Unexpected PushT interface")
    banks, info = {}, {}
    for hold in (False, True):
        name = "space_held" if hold else "space"
        stream = Stream(train, base, adapter, "train", hold)
        basis, indices, info[name] = fit_bank(stream, targets, b, folder / f"{name}_bank.pt")
        banks[hold] = basis, indices
        print("Fitted", name, info[name], flush=True)
    del train, targets, stream
    val, y, basis_val, val_base, val_adapter, seed, scratch = Q.load(args, "validation", device)
    if len(val["q"]) != 96 or seed != actor or scratch != folder:
        raise ValueError("Unexpected validation split")
    for m, n in ((base, val_base), (adapter, val_adapter)):
        torch.testing.assert_close(m.state_dict(), n.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(b, basis_val, rtol=0, atol=0)
    source = Stream(val, base, adapter, "validation")
    paths, details = choose(source, banks[False][1], banks[False][0], actor)
    held = Stream(val, base, adapter, "validation", hold=True)
    hp, hd = choose(held, banks[True][1], banks[True][0], actor)
    np.testing.assert_array_equal(paths["reservoir"], hp["reservoir"])
    paths["space_reservoir"] = paths.pop("reservoir")
    details["space_reservoir"] = details.pop("reservoir")
    paths["space_held"], details["space_held"] = hp["space_paper"], hd["space_paper"]
    extra, rule_details = rules(source, y, b)
    paths.update(extra)
    details.update(rule_details)
    metrics = {k: score(source, y, b, p) for k, p in paths.items()}
    saved = folder / "space_paths.npz"
    np.savez_compressed(saved, **paths)
    info.update(details=details, queries=int((source.q-S.FIRST+1).sum()), actor=actor,
                paths_sha256=A.sha(saved), seconds=perf_counter()-started, device=str(device),
                script_sha256=A.sha(Path(__file__)), adapter_sha256=A.sha(Path(S.__file__)))
    Q.save(args, "space", metrics, info)


if __name__ == "__main__":
    parser = Q.parser()
    parser.add_argument("--suite", choices=("all",), default="all")
    run(parser.parse_args())
