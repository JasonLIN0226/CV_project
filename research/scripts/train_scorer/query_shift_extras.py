"""Additional published-method adaptations for the all-query PushT control.

All forecasts use the same frozen world model. PaFu-KV's attention model supplies
training labels only, except for the separately named attention baseline. Online
FrameMorrow retains actual frames. PACC folds them into two synthetic tokens.
"""
import fcntl
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from bounded_memory.environments.pusht import compression_baselines as C
from bounded_memory.environments.pusht import other_baselines as O
from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_learned_pafu as PA
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import query_shift_common as Q

FIRST = A.F.FIRST
ARMS = ("pafu", "fm_ijepa_online", "fm_dinov2_online", "pacc_recurrent",
        "fm_ijepa_published", "fm_dinov2_published", "pacc_full")


class Inputs(C._Inputs):
    """PACC wrapper for A6's feature, executed action, age slot order."""
    def read(self, model, projected, actions, ages, valid):
        base, adapter = model
        ctx = torch.cat([self.present.flatten(1), self.future_actions.flatten(1)], -1)
        slots = torch.cat([projected, actions, ages[..., None] / 64.], -1)
        mask = valid.bool()
        return base(ctx) + adapter(ctx, slots.masked_fill(~mask[..., None], 0.), mask)


class Prefixes:
    def __init__(self, d):
        self.d = d
        self.queries = d["q"].cpu().numpy()

    def inputs(self, indices, clocks):
        d = self.d
        device = d["q"].device
        rows = torch.as_tensor(indices, device=device)
        t = torch.as_tensor(clocks, device=device)
        idx, valid = A.slot_indices(t, "full")
        ctx = A.context(d, rows, t)
        n = A.R * (A.RANK + 2)
        return Inputs(ctx[:, :n].reshape(len(rows), A.R, -1), ctx[:, n:].reshape(len(rows), -1, 2),
                      A.select(d["p"], rows, idx), A.actions(d, rows, idx),
                      (t[:, None] - idx).float(), valid,
                      A.select(d["actions"], rows, idx + A.R - 1))


def corpus_rows(source, version, split, d):
    name = P.VERSIONS[version]["corpus"]
    index = source / name / "observation_index.json"
    records = P.split(json.loads(index.read_text())["records"])[split]
    if [r["query_frame"] for r in records] != d["q"].tolist() or len(records) != len({r["id"] for r in records}):
        raise ValueError("Changed episode order or duplicate episodes")
    return name, records, P.sha(index)


def frame_data(source, version, split, d, b, arm):
    """Training receives continuation features. Validation receives prefixes only."""
    name, rows, index = corpus_rows(source, version, split, d)
    dino = arm.startswith("fm_dinov2_")
    published = arm.endswith("_published")
    path = source / (name + "-dinov2") if dino else source / (name + "-ijepa") / "features"
    if dino:
        meta = json.loads((path / "metadata.json").read_text())
        if meta["corpus"] != name or meta["input_index_sha256"] != index:
            raise ValueError("DINOv2 descriptors refer to a different corpus")
    actions = d["actions"].cpu().numpy()
    mean, std = b["mean"].cpu().numpy(), b["std"].cpu().numpy()
    projections = {k: b[k].cpu() for k in ("proj", "center")}
    observed = d["p"].cpu()
    episodes, visual = [], {}
    digest = hashlib.sha256()
    for r, row in enumerate(rows):
        key, q = row["id"], row["query_frame"]
        n = q + 1 + (max(A.HORIZONS) if split == "train" else 0)
        z = np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)[:n].astype(np.float32)
        if z.shape != (n, 768 if dino else len(mean)) or not np.isfinite(z).all():
            raise ValueError(f"Bad FrameMorrow features for {key}")
        if not dino:
            z = (z - mean) / std
            projected = (torch.from_numpy(z[:q+1]) - projections["center"]) @ projections["proj"]
            torch.testing.assert_close(projected, observed[r, :q+1], atol=2e-4, rtol=1e-5)
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(z).view(np.uint8))
        visual[key] = z
        end = q + (max(A.HORIZONS) if published else 0)
        episodes.append(SimpleNamespace(id=key, pair=row["family_id"], q=q, actions=actions[r, :end]))
    return episodes, visual, dict(index=index, visual=digest.hexdigest(), count=len(episodes))


@torch.inference_mode()
def frame_traces(model, episodes, visual, arm, device):
    """Native selection on each prefix, with bounded online or full-history access."""
    fm = C.fm
    published = arm.endswith("_published")
    traces = [[] for _ in episodes]
    held = [[0, 1] for _ in episodes]
    for t in range(FIRST, max(e.q for e in episodes) + 1):
        live = [i for i, e in enumerate(episodes) if e.q >= t]
        if published:
            views = [SimpleNamespace(id=episodes[i].id, q=t, actions=episodes[i].actions) for i in live]
            history = {e.id: visual[e.id][:t+1] for e in views}
            pairs = fm.select_published(model, views, history, device)
        else:
            pools = [held[i] + [t-A.R] for i in live]
            rows = []
            for i, pool in zip(live, pools, strict=True):
                e = episodes[i]
                v = visual[e.id]
                rows.append(dict(history=v[pool], recent=v[t-A.R+1:t+1],
                                 condition=fm._condition(e, t, "online")))
            scores = model(**fm._student_kwargs(fm._collate(rows, device, with_future=False)))
            pairs = [[f for j, f in enumerate(pool) if j != discard]
                     for pool, discard in zip(pools, scores.argmin(-1).tolist(), strict=True)]
        for i, pair in zip(live, pairs, strict=True):
            held[i] = pair
            traces[i].append(pair)
    if not published and held != fm.select_online(model, episodes, visual, device):
        raise ValueError("FrameMorrow streaming replay mismatch")
    return traces


@torch.no_grad()
def extra_frames(source, version, d, b):
    """Project only the auxiliary teacher's six additional training observations."""
    name, rows, _ = corpus_rows(source, version, "train", d)
    bank = source / (name + "-ijepa") / "features"
    past, future = [], []
    for row in rows:
        t = row["query_frame"]
        z = np.load(bank / (row["id"] + ".npy"), mmap_mode="r", allow_pickle=False)
        past.append(z[t].copy())
        future.append(z[t+1:t+7].copy())
    recent = torch.from_numpy(np.stack(past))
    frames = torch.from_numpy(np.stack(future))
    projected = ((recent - b["mean"]) / b["std"] - b["center"]) @ b["proj"]
    torch.testing.assert_close(projected, d["p"][torch.arange(len(rows)), d["q"]], atol=2e-4, rtol=1e-5)
    extra = ((frames - b["mean"]) / b["std"] - b["center"]) @ b["proj"]
    if extra.shape != (len(rows), 6, A.RANK) or not torch.isfinite(extra).all():
        raise ValueError("Incomplete PaFu-KV salience probes")
    return extra


@torch.inference_mode()
def attention_traces(model, episodes):
    traces = []
    for e in episodes:
        trace, kept = [], [0, 1]
        for t in range(FIRST, e.q+1):
            arrival = t - A.R
            pool = kept + [arrival]
            weights = O.pooling_attention(model, torch.from_numpy(e.p[pool])[None], torch.from_numpy(e.p[t:t+1]))
            kept = O.update("attention", kept, arrival, t, A.R, {}, None, dict(zip(pool, weights[0].tolist())), None)
            trace.append(kept)
        traces.append(trace)
    if [trace[-1] for trace in traces] != O._select_attention(model, episodes, "cpu"):
        raise ValueError("Auxiliary attention streaming replay mismatch")
    return traces


def validate_traces(traces, q, published):
    for trace, end in zip(traces, q.tolist(), strict=True):
        if len(trace) != end - FIRST + 1:
            raise ValueError("Missing query")
        previous = {0, 1}
        for t, pair in enumerate(trace, FIRST):
            if not (len(pair) == 2 and 0 <= pair[0] < pair[1] <= t - A.R):
                raise ValueError("Invalid retained pair")
            if not published and not set(pair) <= previous | {t-A.R}:
                raise ValueError("Retrieved a previously evicted frame")
            previous = set(pair)


@torch.inference_mode()
def score(data, *, traces=None, compressor=None, variant=None):
    d, y, b, base, adapter, _, _ = data
    q = d["q"]
    if traces is not None:
        validate_traces(traces, q, variant == "published")
    prefixes = Prefixes(d)
    losses = torch.zeros(len(q), int(q.max())+1, len(A.HORIZONS), device=q.device)
    for t in range(FIRST, int(q.max())+1):
        rows = torch.where(q >= t)[0]
        query = torch.full_like(rows, t)
        ctx = A.context(d, rows, query)
        if traces is not None:
            idx = torch.tensor([traces[i][t-FIRST] for i in rows.tolist()], device=q.device)
            valid = torch.ones_like(idx, dtype=torch.bool)
            pred = base(ctx) + adapter(ctx, A.slots(d, rows, query, idx, valid), valid)
        else:
            inputs = prefixes.inputs(rows, query)
            idx, valid = A.slot_indices(query, "full")
            reference = base(ctx) + adapter(ctx, A.slots(d, rows, query, idx, valid), valid)
            torch.testing.assert_close(inputs.full_teacher((base, adapter)), reference)
            pred = inputs.compress((base, adapter), compressor, variant)
        losses[rows, t] = A.mse(pred, y["y"][rows, t], y["squared"][rows, t], b)
    if not torch.isfinite(losses).all() or losses.min() < 0 or q.min() <= FIRST:
        raise ValueError("Invalid forecast error")
    avg = losses.double().mean(-1)
    terminal = avg[torch.arange(len(q), device=q.device), q]
    early = (avg.sum(-1)-terminal) / (q-FIRST)
    metrics = dict(early=early.tolist(), terminal=terminal.tolist())
    for h, channel in zip(A.HORIZONS, losses.double().unbind(-1), strict=True):
        end = channel[torch.arange(len(q), device=q.device), q]
        metrics[f"early_{h}"] = ((channel.sum(-1)-end)/(q-FIRST)).tolist()
        metrics[f"terminal_{h}"] = end.tolist()
    return metrics, losses.cpu()


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        if torch.is_tensor(value):
            h.update(value.detach().cpu().contiguous().numpy().view(np.uint8))
        elif isinstance(value, Path):
            h.update(P.sha(value).encode())
        else:
            h.update(str(value).encode())
    return h.hexdigest()


def frozen_identity(base, adapter):
    if any(net.training or any(p.requires_grad for p in net.parameters()) for net in (base, adapter)):
        raise ValueError("World model should already be frozen")
    return digest(*base.state_dict().values(), *adapter.state_dict().values())


def cache_path(args, version, actor, name, tag):
    folder = Q.storage(args) / "extra_cache" / version / str(actor)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}_{tag}.pt"


def pafu_batch(d, rows, t):
    """The auxiliary model's native displacement inputs at any permitted query."""
    p, actions = d["p"], d["actions"]
    idx = torch.arange(p.size(1)-A.R, device=t.device)
    mask = idx[None] <= t[:, None] - A.R
    keys = p[rows, :len(idx)]
    plans = t[:, None] + torch.arange(max(A.HORIZONS), device=t.device)
    delta = actions[rows, t-1][:, None] - actions[rows[:, None], (idx-1).clamp_min(0)]
    return dict(projected_z=keys.masked_fill(~mask[..., None], 0.), projected_current=p[rows, t],
                age=(t[:, None]-idx).float().masked_fill(~mask, 0.), past_actions=delta.masked_fill(~mask[..., None], 0.),
                actions=A.select(actions, rows, plans), mask=mask, type=mask.long(),
                z=p.new_zeros((len(rows), len(idx), 1)), current=p.new_zeros((len(rows), A.RANK)))


def train_auxiliary(d, y, seed, schedule):
    """Keep the 120 x 45 updates and original auxiliary network. Change query times only."""
    q = d["q"]
    device = q.device
    torch.manual_seed(seed)
    net = O.DynamicsPredictor(A.RANK, {"hidden": 128, "dropout": 0.0}, A.HORIZONS).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.StepLR(opt, step_size=40, gamma=.5)
    order = np.random.default_rng(seed)
    if schedule == "final":
        clocks = q[None].expand(120, -1)
        weights = torch.ones_like(clocks, dtype=torch.float32)
    else:
        from scripts.train_scorer import query_shift_world as W
        blocks = [W.schedule(q, seed + offset, schedule) for offset in (0, 10000)]
        clocks, weights = (torch.cat(parts).to(device) for parts in zip(*blocks, strict=True))
        if clocks.shape != (120, len(q)) or weights.shape != clocks.shape:
            raise ValueError("Wrong query schedule")
    visits = torch.bincount(clocks.flatten(), minlength=int(q.max())+1).cpu().numpy()
    curve = []
    for epoch in range(120):
        t = clocks[epoch]
        total = torch.zeros((), device=device)
        for rows in torch.as_tensor(order.permutation(len(q)), device=device).split(64):
            batch = pafu_batch(d, rows, t[rows])
            target = d["y"][rows] if schedule == "final" else y["y"][rows, t[rows]]
            opt.zero_grad(set_to_none=True)
            prediction = net(batch)
            if schedule == "final":
                loss = torch.nn.functional.mse_loss(prediction, target)
            else:
                per_episode = (prediction-target).square().mean((1, 2))
                loss = (per_episode * weights[epoch, rows]).mean()
            loss.backward()
            opt.step()
            total += loss.detach() * len(rows)
        decay.step()
        if epoch == 0 or (epoch+1) % 40 == 0:
            curve.append(total.item()/len(q))
            print("PaFu auxiliary", schedule, epoch+1, curve[-1], flush=True)
    if not np.isfinite(curve).all() or (schedule != "final" and visits[FIRST:].min() == 0):
        raise ValueError("Invalid auxiliary fit or unvisited clocks")
    return net.cpu().eval().requires_grad_(False), dict(clock_counts=visits.tolist(), mse=curve, updates=120*45)


def pafu_heads():
    return {"pafu_write": O.pafu.SalienceHead(3*A.RANK),
            "pafu_rescore": O.pafu_repo.SalienceStudent(5*A.RANK+1),
            "aux_attention": O.DynamicsPredictor(A.RANK, {"hidden": 128, "dropout": 0.0}, A.HORIZONS)}


def pafu_fit(args, version, train, schedule, extra):
    d, y, _, _, _, actor, _ = train
    fields = ("p", "actions", "q", "y")
    modules = [Path(f) for f in PA.sources() if "predictors" not in Path(f).parts]
    tag = digest(Path(__file__), *modules, Path(__file__).with_name("query_shift_world.py"),
                 torch.__version__, d["q"].device.type, schedule, *(d[k] for k in fields), y["y"], extra)
    path = cache_path(args, version, actor, f"pafu_{schedule}", tag)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = path.is_file()
        if not cached:
            start = monotonic()
            aux, details = train_auxiliary(d, y, actor, schedule)
            details.update(seconds=monotonic()-start, parameters=A.count(aux))
            models, info = {"aux_attention": aux}, {"aux_attention": details}
            episodes = PA.views({k: d[k].cpu() for k in fields}, extra)
            for name, module in PA.ARMS.items():
                start = monotonic()
                student, details = module.train(aux, episodes, actor, "cpu")
                details.update(seconds=monotonic()-start, parameters=A.count(student),
                               updates=1000 if name == "pafu_write" else 100)
                models[name], info[name] = student, details
            A.F.atomic_save(dict(weights={k: m.state_dict() for k, m in models.items()}, training=info), path)
        payload = A.load(path, "cpu")
    models = pafu_heads()
    for k, model in models.items():
        model.load_state_dict(payload["weights"][k])
        model.eval().requires_grad_(False)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite PaFu-KV weights")
    return models, dict(schedule=schedule, cached=cached, sha256=A.sha(path), training=payload["training"])


def pafu_traces(models, d):
    views = PA.views({k: d[k].cpu() for k in ("p", "actions", "q")})
    result = dict(aux_attention=attention_traces(models["aux_attention"], views))
    for key, module in PA.ARMS.items():
        model = models[key]
        traces = [PA.replay(key, model, e) for e in views]
        native = module.select(model, views, "cpu") if key == "pafu_write" else module.select(model, views)
        if [trace[-1] for trace in traces] != native:
            raise ValueError(f"{key} streaming replay mismatch")
        result[key] = traces
    return result


def fit(args, version, arm, train, device):
    d, _, b, base, adapter, actor, folder = train
    if len(d["q"]) != 2880 or set(d) != A.TRAIN_KEYS:
        raise ValueError("Fitting must receive only the sanitized training episodes")
    common = (Path(__file__), str(torch.__version__), actor, version)
    if arm == "pafu":
        extra = extra_frames(args.source, version, {k: d[k].cpu() for k in ("q", "p")},
                             {k: b[k].cpu() for k in ("mean", "std", "center", "proj")})
        models, info = {}, {}
        for schedule in (["final", "balanced"] if args.condition == "balanced" else ["final"]):
            models[schedule], info[schedule] = pafu_fit(args, version, train, schedule, extra)
        return models, info
    variant = arm.split("_")[-1]
    if arm.startswith("fm_"):
        episodes, visual, inputs = frame_data(args.source, version, "train", d, b, arm)
        index = Q.read(Q.archive_root(args)/Q.X.T.SOURCE/version/"inputs.json")["index"]
        if inputs["index"] != index:
            raise ValueError("Mismatched FrameMorrow observation index")
        source = Path(C.fm.__file__)
        tag = digest(*common, source, source.parent/"gate.py", source.parent/"reference"/"losses.py",
                     source.parent/"reference"/"model.py", arm, inputs, d["actions"], d["q"])
        # The FrameMorrow trainer never calls the forecasting model. When the
        # observation/command data, selector seed and code agree, reuse that fit.
        path = cache_path(args, version, actor, arm, tag)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cached = path.is_file()
            model, log = C.fm.train(episodes, visual, actor, device, variant=variant,
                                    checkpoint=path, tag=tag)
        return model, dict(training=log, inputs=inputs, previous_checkpoint=cached, sha256=A.sha(path))
    tag = digest(*common, Path(C.__file__), arm, frozen_identity(base, adapter), d["actions"], d["p"], d["q"])
    path = folder / f"{arm}_{tag}.pt"
    model, log = C._train_compressor((base, adapter), Prefixes(d), variant, actor, device, b["mean"].numel(),
                                      checkpoint=path, tag=tag)
    return model, dict(training=log, parameters=A.count(model), sha256=A.sha(path))


def run(args, arm):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    version, seed = Q.TASKS[args.task]
    train = Q.load(args, "train", device)
    _, _, _, base, adapter, actor, folder = train
    identity = frozen_identity(base, adapter)
    stamp = A.timer(device)
    print("Fitting", args.condition, version, seed, actor, arm, flush=True)
    models, info = fit(args, version, arm, train, device)
    fit_seconds = A.timer(device)-stamp
    if frozen_identity(base, adapter) != identity:
        raise ValueError("Frozen world model changed during training")
    del train
    val = Q.load(args, "validation", device)
    if frozen_identity(val[3], val[4]) != identity:
        raise ValueError("Validation world model differs from training")
    stamp = A.timer(device)
    discrete = {}
    if arm == "pafu":
        for schedule, nets in models.items():
            suffix = "" if schedule == "final" else "_balanced"
            traces = pafu_traces(nets, val[0])
            discrete.update({k + suffix: v for k, v in traces.items()})
    elif arm.startswith("fm_"):
        episodes, visual, inputs = frame_data(args.source, version, "validation", val[0], val[2], arm)
        if inputs["index"] != info["inputs"]["index"]:
            raise ValueError("Changed observation index")
        info["development"] = inputs
        discrete[arm] = frame_traces(models, episodes, visual, arm, device)
    replay_seconds = A.timer(device)-stamp
    methods, losses = {}, {}
    variant = arm.split("_")[-1]
    if discrete:
        for key, traces in discrete.items():
            methods[key], losses[key] = score(val, traces=traces, variant=variant)
    else:
        methods[arm], losses[arm] = score(val, compressor=models, variant=variant)
    file = folder / f"extra_{arm}_queries.pt"
    A.F.atomic_save(dict(q=val[0]["q"].cpu(), pairs=discrete, errors=losses), file)
    Q.save(args, f"extra_{arm}", methods, dict(fit=info, fit_seconds=fit_seconds, replay_seconds=replay_seconds,
           world_weights=identity, queries_sha256=A.sha(file), code=A.sha(Path(__file__)), device=str(device)))


def main():
    parser = Q.parser()
    parser.add_argument("--suite", choices=(*ARMS, "all"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--also-final", action="store_true", help="Score the final-time world after balanced")
    args = parser.parse_args()
    if args.also_final and args.condition != "balanced":
        parser.error("--also-final requires --condition balanced")
    if args.source is None:
        args.source = args.work.parent / "pusht"
    sys.addaudithook(P.block_private)
    for arm in ARMS if args.suite == "all" else (args.suite,):
        run(args, arm)
        if args.also_final:
            run(SimpleNamespace(**{**vars(args), "condition": "final"}), arm)


if __name__ == "__main__":
    main()
