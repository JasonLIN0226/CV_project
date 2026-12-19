"""Between-episode updates on fresh paired AI2-THOR restoration streams."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import room_feedback_collect as sim
from scripts.train_scorer import room_exact_dp as dp
from scripts.train_scorer import room_feedback as h


RULES = ('selector', 'model', 'joint')
MODES = ('frozen', *RULES, *('offline_' + x for x in RULES))
PAIRS = torch.tensor([(i, j) for j in range(1, h.T-h.R) for i in range(j)])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visits(index, offline=False):
    rng = np.random.default_rng((588210 if offline else 388210) + index)
    for step in range(72):
        shift = not offline and 24 <= step < 48
        room = int(rng.integers(6, 17)) if offline else index + (21 if shift else 1)
        mask, reset = int(rng.integers(8)), int(rng.integers(2))
        sites = np.r_[rng.permutation(3), rng.permutation(3), rng.integers(3, size=4)]
        views = 2 * sites + rng.integers(2, size=10)
        goal = int(rng.choice(3, p=[.125, .75, .125] if shift else None))
        yield room, mask, reset, views, goal


def stream(world, values, mask, reset, views):
    frames = np.concatenate((world['rgb'][mask, views], world['transit'][reset]))
    colors = np.concatenate((frames.mean((1, 2)), frames.std((1, 2))), axis=-1).astype(np.float32) / 255
    sites = np.r_[views // 2, np.full(5, 3)]
    probs = np.r_[values[mask, views], np.full(5, .5, np.float32)]
    return np.column_stack((np.eye(4, dtype=np.float32)[sites], colors, probs, abs(probs-.5)*2))


def site_summary(frames, goal):
    sums, counts = np.zeros(3, np.float32), np.zeros(3, np.uint8)
    for x in frames:
        k = int(x[:4].argmax())
        if k < 3:
            sums[k] += x[10]
            counts[k] += 1
    return float(sums[goal]/counts[goal]) if counts[goal] else .5


def probabilities(mean, count, sites, params):
    slope, bias = params[sites].unbind(-1)
    z = torch.logit(mean, eps=1e-6)
    predicted = torch.sigmoid(slope*z + bias)
    return torch.where(count > 0, predicted, .5)


class Policy:
    def __init__(self, seed, state, rule):
        self.selector = dp.selector(49, seed, state).eval()
        self.selector.requires_grad_(rule in ('selector', 'joint'))
        self.model = torch.tensor([[1., 0.]] * 3, requires_grad=rule in ('model', 'joint'))
        groups = []
        if rule in ('selector', 'joint'):
            groups.append(dict(params=list(self.selector.parameters()), lr=.001))
        if self.model.requires_grad:
            groups.append(dict(params=[self.model], lr=.03))
        self.opt = torch.optim.AdamW(groups, weight_decay=0) if groups else None
        self.param = [p for g in groups for p in g['params']]
        self.updates, self.examples, self.seconds = 0, 0, 0.

    @torch.no_grad()
    def write(self, frames):
        recent, old = [], []
        for t, x in enumerate(frames):
            recent.append((t, x))
            if len(recent) <= h.R:
                continue
            old.append(recent.pop(0))
            if len(old) <= h.B:
                continue
            times, records = zip(*old)
            m = np.stack(records)
            window = np.stack([e[1] for e in recent]).mean(0)
            age = np.log1p(t-np.asarray(times))[:, None] / np.log(65)
            pooled = np.concatenate((m, m-x, np.broadcast_to(x, m.shape),
                                     np.broadcast_to(window, m.shape), age), axis=1)
            drop = self.selector(torch.tensor(pooled[None], dtype=torch.float32)).argmax().item()
            old.pop(drop)
        return old

    @torch.no_grad()
    def forecast(self, old, goal):
        hits = [x[10] for _, x in old if x[goal]]
        if not hits:
            return .5
        avg = torch.tensor(hits).mean()
        return float(probabilities(avg, torch.tensor(len(hits)), goal, self.model))


class Replay:
    def __init__(self):
        self.x = np.empty((8, h.T, 12), np.float32)
        self.y = np.empty((8, 2), np.uint8)
        self.used, self.next = 0, 0

    def update(self, policy, features, goal, command, reward):
        start = time.perf_counter()
        self.x[self.next] = features
        self.y[self.next] = (goal, command if reward else 1-command)
        self.used, self.next = min(self.used + 1, 8), (self.next + 1) % 8
        batch = self.x[:self.used]
        targets, y = torch.from_numpy(self.y[:self.used].astype(np.int64)).T
        branches, x = dp.graph(batch)
        logits = policy.selector(x.flatten(0, 1)).reshape(self.used, -1, 3)
        candidates = torch.from_numpy(batch)[:, PAIRS]
        relevant = candidates[..., :3].argmax(-1) == targets[:, None, None]
        relevant &= candidates[..., 3] == 0
        count = relevant.sum(-1)
        mean = (candidates[..., 10]*relevant).sum(-1)/count.clamp_min(1)
        pred = probabilities(mean, count, targets[:, None], policy.model)
        prices = [0.] * (len(branches)-1) + [(pred - y[:, None]).square()]
        loss = dp.risk(logits, branches, prices).mean()
        policy.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.param, 1., error_if_nonfinite=True)
        policy.opt.step()
        policy.seconds += time.perf_counter()-start
        policy.updates += 1
        policy.examples += self.used


def prepare(args, worlds, seed):
    file = args.work / 'fits' / 'open' / f'seed_{seed}' / 'models.pt'
    trained = torch.load(file, map_location='cpu', weights_only=True)
    cnn = h.SiteReader().eval()
    cnn.load_state_dict(trained['reader'])
    values = {}
    with torch.no_grad():
        for room, world in worlds.items():
            world['read'] = cnn(h.images(world['rgb'])).sigmoid().reshape(8, 6).numpy()
            values[room] = world['read']
    policies = {mode: Policy(seed, trained['selectors']['terminal'], mode.removeprefix('offline_'))
                for mode in MODES}
    old = args.out.parent / 'room_feedback_20261211' / f'open-{seed}.json'
    baseline = [r for r in json.loads(old.read_text())['rows'] if r['method'] == 'terminal']
    val = h.make_examples(worlds, 'val')
    scores = h.sensors(worlds, val)
    f = h.frame_features(val, scores)
    model = policies['frozen']
    path = h.roll(f, None, 'learned', model.selector)[1][-1]
    p = h.forecasts(val, scores, h.T-1, path)[:, 0]
    if len(baseline) != 720:
        raise ValueError('Expected the complete original validation set')
    np.testing.assert_allclose(p, [r['p'] for r in baseline], atol=1.e-5)
    np.testing.assert_array_equal(p >= .5, [r['p'] >= .5 for r in baseline])
    for i in range(0, 720, 37):
        old = model.write(f[i])
        np.testing.assert_array_equal([t for t, _ in old], path[i])
        np.testing.assert_allclose(model.forecast(old, val['goal'][i]), p[i], atol=1.e-6)
    print('Replayed original offline forecasts', seed, len(baseline))
    buffers = {k: Replay() for k in RULES}
    if args.mode == 'test':
        dp.check_tree(dp.graph(f[:1])[0])
    for room, mask, reset, views, goal in visits(args.index, offline=True):
        x = stream(worlds[room], values[room], mask, reset, views)
        for k in RULES:
            policy = policies['offline_'+k]
            action = int(policy.forecast(policy.write(x), goal) >= .5)
            actual = worlds[room]['after'][reset, goal, action]
            if actual != action or not worlds[room]['ok'][reset, goal, action]:
                raise ValueError('Invalid measured training transition')
            reward = bool(actual == worlds[room]['probes'][mask, goal])
            buffers[k].update(policy, x, goal, action, reward)
        if args.mode == 'test':
            break
    return policies, values, sha(file)


def execute(c, sites, goal, reset, command, recorded):
    for site in sites:
        if not sim.set_bit(c, 'open', site['id'], reset, True):
            raise RuntimeError('Reset failed')
    if any(sim.state(sim.objmap(c)[s['id']], 'open') != reset for s in sites):
        raise RuntimeError('Reset did not persist')
    site = sites[goal]
    if not sim.visit(c, site['views'][0]).metadata['lastActionSuccess']:
        raise RuntimeError('Physical waypoint unreachable')
    if not sim.set_bit(c, 'open', site['id'], command, False):
        raise RuntimeError('Physical command failed')
    after = int(sim.state(sim.objmap(c)[site['id']], 'open'))
    if after != command or after != recorded:
        raise RuntimeError('Physical transition disagreed with archive')
    return after


def run(args):
    worlds = h.rooms(args.work, 'open')
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError('Unexpected rooms in development replay')
    models, values, hashes = {}, {}, {}
    seeds = h.SEEDS if args.mode == 'run' else h.SEEDS[:1]
    for seed in seeds:
        models[seed], values[seed], hashes[seed] = prepare(args, worlds, seed)
    buffers = {(s, k): Replay() for s in seeds for k in RULES}
    c = sim.project_controller(args.cache)
    records, prev, timings = [], None, dict(inference=0., simulator=0.)
    job = os.environ['SLURM_JOB_ID']
    scratch = Path(os.environ['XDG_RUNTIME_DIR'])
    try:
        with (scratch / 'predictions.jsonl').open('x') as committed:
            for t, (rm, mask, reset, views, goal) in enumerate(visits(args.index)):
                if rm != prev:
                    c.reset(f'FloorPlan{rm}')
                    sites = json.loads((args.work / 'open' / f'FloorPlan{rm}.json').read_text())
                    prev = rm
                start = time.perf_counter()
                inputs, decisions = {}, {}
                for seed in seeds:
                    x = stream(worlds[rm], values[seed][rm], mask, reset, views)
                    inputs[seed] = x
                    picks = {}
                    for k, policy in models[seed].items():
                        archived = policy.write(iter(x))
                        picks[k] = policy.forecast(archived, goal)
                    picks['summary'] = site_summary(x, goal)
                    picks['recent'] = .5
                    decisions[seed] = dict(p=picks, command={k: int(p >= .5) for k, p in picks.items()})
                event = dict(step=t, room=rm, request=goal, reset=reset, choices=decisions)
                committed.write(json.dumps(event, allow_nan=False) + '\n')
                committed.flush()
                timings['inference'] += time.perf_counter() - start
                begin = time.perf_counter()
                commands = sorted({a for d in decisions.values() for a in d['command'].values()})
                after = {a: execute(c, sites, goal, reset, a, worlds[rm]['after'][reset, goal, a])
                         for a in commands}
                timings['simulator'] += time.perf_counter() - begin
                for seed in seeds:
                    d = decisions[seed]
                    d['reward'] = {k: int(after[a] == worlds[rm]['probes'][mask, goal])
                                   for k, a in d['command'].items()}
                    for k in RULES:
                        buffers[seed, k].update(models[seed][k], inputs[seed], goal,
                                                d['command'][k], d['reward'][k])
                event.update(verified_after=after, arrangement=mask, views=views.tolist())
                records.append(event)
                if (t+1) % 8 == 0:
                    print('Completed verified steps', t+1, 'room', rm)
                if args.mode == 'test':
                    break
    finally:
        c.stop()
    trained = {s: {k: dict(updates=p.updates, examples=p.examples, seconds=p.seconds)
                   for k, p in models[s].items()} for s in seeds}
    report = dict(job=job, array=os.getenv('SLURM_ARRAY_JOB_ID'), index=args.index, mode=args.mode,
                  unity=sim.THOR_COMMIT, timings=timings, records=records, checkpoint_sha256=hashes,
                  protocol_sha256=sha(args.out / 'online_protocol.md'), code_sha256=sha(Path(__file__)),
                  training=trained, committed_sha256=sha(scratch / 'predictions.jsonl'))
    with (args.out / f'online_{job}.json').open('x') as f:
        json.dump(report, f, allow_nan=False)
    print('Verified', len(records), 'visits with', sum(len(x['verified_after']) for x in records), 'physical commands')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'test'))
    for name in ('work', 'out', 'cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--index', type=int, choices=range(5), required=True)
    run(parser.parse_args())
