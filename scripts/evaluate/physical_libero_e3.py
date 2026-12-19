"""E3 on the predeclared precision variant with the frozen RGB success model."""
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as q
from scripts.evaluate import physical_libero_camera_score as c

G = len(f.GOALS)
NF, NV = 3*len(f.FIT), 3*len(f.VAL)
PAIRS = tuple(combinations(range(7), 2))
LIMIT = 2*(128*128*3+1)
WORK = f.ROOT/"build/libero_physical"
SEEDS = (17, 29, 43)


def expected(dist, y):
    keep = dist <= np.partition(dist, 4, axis=-1)[..., 4, None]
    return (keep/keep.sum(-1, keepdims=True)) @ y.reshape(len(y), -1)


def decisions(dist, y):
    return expected(dist, y).reshape(len(dist), G, -1).argmax(-1)


def pool(x, side):
    n, t, h, w, channels = x.shape
    assert h == w and not h % side
    d = h//side
    avg = x.reshape(n, t, side, d, side, d, channels).mean((3, 5))
    return np.rint(avg).astype(np.uint8)


def write(distances, targets, goal=None):
    """Only incoming and two currently retained frames can contribute to expected success."""
    if distances.shape != (7, len(targets)) or goal not in (None, 0, 1, 2):
        raise ValueError("Invalid observation slots")
    kept = (0, 1)
    path = [kept]
    for incoming in range(2, 7):
        visible = kept+(incoming,)
        d = distances[list(visible)]
        triples = d.sum(0)
        values = expected(np.stack((triples, triples-d[0], triples-d[1], triples-d[2])), targets)
        q_pool, *survivors = values.reshape(4, G, 16)
        actions = np.argmax(survivors, axis=-1)
        score = q_pool[np.arange(G), actions]
        drop = int(np.argmax(score.mean(1) if goal is None else score[:, goal]))
        kept = tuple(v for i, v in enumerate(visible) if i != drop)
        path.append(kept)
    return path


def select(distances, now, y):
    records, commands = {}, []
    for g in (None, *range(G)):
        paths = np.array([write(d.T, y, g) for d in distances])
        records["causal" if g is None else str(g)] = paths.tolist()
        cost = now.copy()
        for i, (j, k) in enumerate(paths[:, -1]):
            cost[i] += distances[i, :, j]+distances[i, :, k]
        a = decisions(cost, y)
        commands.append(a if g is None else a[:, g])
    return dict(causal=commands[0], advance_goal=np.stack(commands[1:], axis=1)), records


def recurrent(images, targets, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    x = torch.from_numpy(images.reshape(len(images), 11, -1)).float()/255.
    flat = x[:NF].flatten(0, 1)
    x = (x-flat.mean(0))/flat.std(0, unbiased=False).clamp_min(.02)
    y = torch.tensor(targets.reshape(NF, -1), dtype=torch.float32)
    state = nn.GRU(x.size(-1), 16, batch_first=True)
    head = nn.Linear(16, y.size(1))
    loss = nn.BCEWithLogitsLoss()
    parameters = [*state.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(parameters, lr=.005, weight_decay=.01)
    begin = time.perf_counter()
    for _ in range(200):
        opt.zero_grad()
        pred = head(state(x[:NF])[1][-1])
        val = loss(pred, y)
        val.backward()
        opt.step()
    seconds = time.perf_counter()-begin
    with torch.no_grad():
        start = time.perf_counter()
        hidden = state(x[NF:])[1]
        scores = head(hidden[-1]).view(NV, G, 16)
        inference = time.perf_counter()-start
        assert hidden.numel()*hidden.element_size() == 64*NV
        args = scores.argmax(-1).numpy()
    record = dict(seed=seed, bce=float(val.detach()), train_seconds=seconds, eval_seconds=inference,
                  parameters=sum(p.numel() for p in parameters), version=str(torch.__version__))
    return args, record


def reactive(actions, train):
    all_clips = []
    for seed in (*f.FIT, *f.VAL):
        metadata = json.loads((f.OUT/f"press/seed_{seed}.json").read_text())
        path = WORK/f"press/seed_{seed}.npz"
        if metadata["observations"] != f.sha(path) or metadata["calls"] != 192:
            raise ValueError("Unverified press prefix")
        if metadata["protocol"] != f.sha(f.OUT/"e3_protocol.md") or metadata["family"] != seed:
            raise ValueError("Press pairing")
        if metadata["prior"] != f.sha(f.OUT/f"families/seed_{seed}.json"):
            raise ValueError("Different action menu")
        if metadata["code"] != f.sha(Path(__file__).with_name("physical_libero_reactive.py")):
            raise ValueError("Changed prefix script")
        all_clips.append(np.load(path, allow_pickle=False)["rgb"])
    clips = np.concatenate(all_clips)
    profiles = actions//4
    chosen = np.full_like(actions, -1)
    for p in range(4):
        dist = c.distance(clips[:, p], NF)
        stroke = decisions(dist, train[..., 4*p:4*p+4])
        match = profiles == p
        chosen[match] = p*4+stroke[match]
    assert (chosen//4 == profiles).all()
    return chosen


def value(table, actions):
    return np.take_along_axis(table, actions[..., None], -1)[..., 0].astype(float)


def main():
    import torch
    torch.set_num_threads(1)
    ids = (*f.FIT, *f.VAL)
    sensors = np.concatenate([c.read(i)[0] for i in ids])
    labels = q.outcomes([s for i in ids for s in q.load(i)["siblings"]])["precision"]
    y, test = labels[:NF], labels[NF:]
    boot = np.random.default_rng(65433).integers(0, len(f.VAL), (20_000, len(f.VAL)))
    now = c.distance(sensors[:, -4:], NF)
    assert np.all(now == now[::3].repeat(3, axis=0))
    d = np.stack([c.distance(sensors[:, t], NF) for t in range(7)], -1)
    commands = {"recent": decisions(now, y), "history": decisions(d.sum(-1)+now, y)}
    pre = json.loads((f.OUT/"vision_summary.json").read_text())["scores"]["precision"]
    for k, v in commands.items():
        np.testing.assert_array_equal(v, pre["actions"][k])
    bounded, paths = select(d, now, y)
    commands.update(bounded)
    pairs = {p: decisions(now+d[:, :, p[0]]+d[:, :, p[1]], y) for p in PAIRS}
    fixed = dict(fifo=(5, 6), contact=(1, 5), fixed=(2, 4), coverage=(0, 6))
    commands.update({k:pairs[p] for k, p in fixed.items()})
    for k in ("causal", "advance_goal"):
        for i, g in np.ndindex((NV, G)):
            key = "causal" if k == "causal" else str(g)
            pair = tuple(paths[key][i][-1])
            assert commands[k][i, g] == pairs[pair][i, g]
    compact = pool(sensors[:, :7], 64)
    commands["coverage64"] = decisions(c.distance(compact, NF)+now, y)
    reduced = pool(sensors[:, :7], 32)
    changes = reduced[:, (2, 4, 6)].astype(np.int16)-reduced[:, :1]
    signature = np.concatenate((reduced[:, :1], changes), 1)
    commands["response"] = decisions(c.distance(signature, NF)+now, y)
    commands["reactive"] = reactive(commands["recent"], y)
    fitted = {}
    gru = pool(sensors, 16)
    for seed in SEEDS:
        commands[f"gru_{seed}"], fitted[seed] = recurrent(gru, y, seed)
    scores = {k:value(test, ids) for k, ids in commands.items()}
    scores["gru"] = np.mean([scores[f"gru_{seed}"] for seed in SEEDS], 0)
    scores["state"] = test.max(-1)
    scores["profile_ceiling"] = np.take_along_axis(test.reshape(NV, G, 4, 4).max(-1),
                                                    (commands["recent"]//4)[..., None], -1)[..., 0]
    bypair = np.array([value(test, pairs[p]) for p in PAIRS])
    scores["random"] = bypair.mean(0)
    scores["shared_pair_ceiling"] = bypair[bypair.mean(-1).argmax(0), np.arange(NV)]
    scores["goal_pair_ceiling"] = bypair.max(0)
    assert (scores["state"] >= scores["goal_pair_ceiling"]).all()
    assert (scores["goal_pair_ceiling"] >= scores["advance_goal"]).all()
    assert (scores["shared_pair_ceiling"].sum(-1) >= scores["causal"].sum(-1)).all()
    assert (scores["profile_ceiling"] >= scores["reactive"]).all()
    means = {k:v.reshape(len(f.VAL), -1).mean(1) for k, v in scores.items()}
    controls = [*fixed, "random", "coverage64", "response", "reactive", "gru", "recent"]
    best = max(controls, key=lambda k: means[k].mean())
    effects = {f"{k}_minus_{a}":q.stats(means[k]-means[a], boot)
               for k in ("history", "causal", "advance_goal", "shared_pair_ceiling", "goal_pair_ceiling")
               for a in dict.fromkeys((*controls, "causal", "history")) if a != k}
    gain = (means["history"]-means["recent"]).mean()
    recovered = (means["causal"]-means["recent"]).mean()
    margin = (means["causal"]-means[best]).mean()
    thresholds = dict(advantage=gain, recovery=recovered/gain if gain>0 else None, margin=margin,
                      passed=bool(gain >= .15 and recovered >= .7*gain and margin >= .10))
    report = dict(source=f.sha(Path(__file__)), protocol=f.sha(f.OUT/"e3_protocol.md"), bytes=LIMIT,
                  training=f.FIT, validation=f.VAL, draws=len(boot), bootstrap=65433, recurrent=fitted,
                  scores={k:q.stats(v, boot) for k, v in means.items()}, effects=effects, strongest=best,
                  thresholds=thresholds, actions={k:v.tolist() for k, v in commands.items()}, paths=paths)
    result = f.OUT/"e3.json"
    if result.exists():
        existing = json.loads(result.read_text())
        for key in ("actions", "scores", "effects", "paths", "strongest", "source", "thresholds", "protocol"):
            if existing[key] != report[key]:
                raise ValueError(f"Changed {key}")
    else:
        with result.open("x") as h:
            h.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(best, thresholds)
    for k, v in report["scores"].items():
        print(k, round(v["points"], 2))
    for k in (f"causal_minus_{best}", "causal_minus_recent", "advance_goal_minus_causal",
              f"shared_pair_ceiling_minus_{best}"):
        print(k, *(round(effects[k][a],2) for a in ("points", "lo", "hi")))


if __name__ == "__main__":
    main()
