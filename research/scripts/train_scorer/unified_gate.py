"""Cued turn adapter for sampled retention using the original frozen Gate world models.

The query is at frame 28 or 44. The first eviction, at frame 6, considers frames
0, 1 and 2. Only the final query has clean future targets for both horizons.
"""
import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory.data.io import file_hash, read_json, require_sha256, write_json, write_npz
from bounded_memory.encoders.ijepa import ENCODER_CONFIG
from bounded_memory.environments.gate.assets import Episode, normalize
from bounded_memory.environments.gate.experiment import open_assets
from bounded_memory.environments.gate.protocol import B, HORIZONS, R, SEEDS, predict_selection
from bounded_memory.methods.deletion_cost.scorer import OnlineState
from bounded_memory.methods.deletion_cost.training import frozen_scorers
from bounded_memory.methods.sampled_risk import greedy_memory
from bounded_memory.predictors.dynamics import project


SPLITS = {25: 'test_id', 41: 'test_long_gap'}


def paths():
    scratch = Path(os.environ['BM_SCRATCH'])
    return (scratch/'gate_team/root',
            Path(os.environ.get('GATE_HOLDOUT', Path.home()/'cv-query-weights-20261220'/'unified_gate_v1')))


def _assets(device):
    root, _ = paths()
    return open_assets({'assets': {'root': root, 'predictor_sha256': 'team'}}, device)


def _holdout(assets, lengths):
    root, work = paths()
    meta = read_json(work/'manifest.json')
    if (meta['config'] != file_hash(root/'resolved_config.json') or meta['seed'] != 6301 or
            meta['revision'] != ENCODER_CONFIG['revision'] or meta['pair_indices'] != list(range(64))):
        raise ValueError('Gate holdout provenance mismatch')
    seen = {r['seed'] for r in assets.records}
    with np.load(root/'features/normalization.npz', allow_pickle=False) as norm:
        normalization = {k: norm[k] for k in ('mean', 'std')}
    episodes = []
    for length in lengths:
        split = SPLITS[length]
        path = require_sha256(work/f'{split}.npz', meta['files'][split], split)
        q = length + R - 1
        with np.load(path, allow_pickle=False) as raw:
            arrays = {k: raw[k] for k in raw.files}
        if arrays['z'].shape != (64, 2, q+7, 5120):
            raise ValueError('Unexpected Gate holdout shape')
        for i in range(64):
            scene = int(arrays['scene'][i])
            if scene in seen:
                raise ValueError('Repeated Gate scene')
            seen.add(scene)
            pair = f'{split}_{i}'
            cue = tuple(map(int, arrays['cue'][i]))
            for j in range(2):
                actions = arrays['actions'][i, j].astype(np.float32)
                prefix = np.concatenate((np.zeros((1, 2), np.float32), actions.cumsum(0)))
                z = normalize(arrays['z'][i, j], normalization)
                episodes.append(Episode(
                    id=f'{pair}_{j}', pair=pair, sibling=f'{pair}_{1-j}', split=split, q=q, cue=cue,
                    evidence=np.asarray([cue[0]]), z=z, p=project(z, assets.basis),
                    actions=actions, classes=arrays['classes'][i, j], prefix=prefix))
    return episodes


class Gate:
    budget = B

    def __init__(self, assets, seed, evaluation):
        train = assets.split('train')
        if len(train) != 1024 or any(e.candidates != 25 for e in train):
            raise ValueError('Expected the complete 1024-episode training set')
        eps = train + evaluation
        device = assets.device
        self.model = assets.predictor(seed)
        self.train_ids = torch.arange(len(train), device=device)
        self.eval_ids = torch.arange(len(train), len(eps), device=device)
        groups = {}
        self.groups = torch.tensor([groups.setdefault(e.pair, len(groups)) for e in eps], device=device)
        self.steps = torch.tensor([e.candidates-B for e in eps], device=device)
        self.cue = torch.tensor([e.cue for e in eps], device=device)
        self.recent = torch.arange(1-R, 1, device=device)
        self.forward = torch.arange(max(HORIZONS), device=device)
        self.horizons = torch.tensor(HORIZONS, device=device)
        self.types = (torch.arange(R+B, device=device) >= R).long()
        self.ages = torch.as_tensor(np.log1p(np.arange(65))/np.log(65.), dtype=torch.float32, device=device)
        self.decoder = [torch.as_tensor(getattr(assets.decoder, k), dtype=torch.float64, device=device)
                        for k in ('mean', 'std', 'weight', 'bias')]

        def stack(key):
            values = [getattr(e, key) for e in eps]
            padded = np.zeros((len(values), max(map(len, values)), *values[0].shape[1:]), values[0].dtype)
            for row, value in zip(padded, values):
                row[:len(value)] = value
            return torch.from_numpy(padded).to(device)

        self.p, self.actions, self.prefix = map(stack, ('p', 'actions', 'prefix'))
        self.z, self.classes = map(stack, ('z', 'classes'))

    def weights(self, steps):
        w = self.p.new_zeros(steps)
        w[-1] = 1.
        return w

    def features(self, rows, clock, pool):
        # OnlineState.features, batched. Only the observed prefix enters this function.
        t = clock + R + B
        r = rows[:, None]
        candidate = self.p[r, pool]
        current = self.p[rows, t][:, None]
        recent = self.p[r, t[:, None] + self.recent].mean(1, keepdim=True)
        age = self.ages[t[:, None]-pool].unsqueeze(-1)
        past = self.prefix[rows, t][:, None] - self.prefix[r, pool]
        last = self.actions[rows, t-1][:, None]
        return torch.cat((candidate, candidate-current, age, past, current.expand_as(candidate),
                          recent.expand_as(candidate), last.expand_as(past)), dim=-1)

    def _predict(self, rows, clock, kept):
        t = clock + R + B
        r = rows[:, None]
        times = torch.cat((t[:, None] + self.recent, kept), dim=1)
        batch = dict(projected_z=self.p[r, times], age=(t[:, None]-times).float(),
                     type=self.types.expand_as(times), mask=torch.ones_like(times, dtype=torch.bool),
                     past_actions=self.prefix[rows, t][:, None]-self.prefix[r, times],
                     current=self.z[rows, t], projected_current=self.p[rows, t],
                     actions=self.actions[r, t[:, None]+self.forward],
                     z=self.p.new_zeros((len(rows), R+B, 1)))
        target = t[:, None]+self.horizons
        pred = self.model(batch)
        return pred, (pred-self.z[r, target]).square().mean(-1), target

    @torch.no_grad()
    def cost(self, rows, clock, kept):
        return self._predict(rows, clock, kept)[1].mean(1)

    @torch.no_grad()
    def metrics(self, rows, clock, kept):
        pred, mse, target = self._predict(rows, clock, kept)
        mean, std, weight, bias = self.decoder
        state = ((pred.double()-mean)/std) @ weight + bias
        route = ((state[..., 0] > 0) == (self.classes[rows[:, None], target] > 0)).float()
        cue = self.cue[rows]
        hit = ((kept >= cue[:, :1]) & (kept <= cue[:, 1:])).any(1)
        return dict(route_accuracy=route.mean(1), route_accuracy_3=route[:, 0],
                    route_accuracy_6=route[:, 1], cue_kept=hit.float(),
                    mse_3=mse[:, 0], mse_6=mse[:, 1])


def load(variant: str, seed: int, device: torch.device):
    assets = _assets(device)
    if variant == 'validation':
        evaluation = assets.split('validation')
    else:
        lengths = tuple(SPLITS) if variant == 'both' else (int(variant),)
        evaluation = _holdout(assets, lengths)
    return Gate(assets, seed, evaluation)


@torch.no_grad()
def reference_replay(device):
    """Score the two published checkpoints on the exact same held-out rows as sampled RL."""
    root, work = paths()
    assets = _assets(device)
    evaluation = _holdout(assets, tuple(SPLITS))
    summary = dict(holdout=file_hash(work/'manifest.json'), adapter=file_hash(__file__), seeds={})
    for seed in SEEDS:
        data = Gate(assets, seed, evaluation)
        models, source = frozen_scorers(root.parent/'extracted/model', seed, device)
        scores = dict(row=data.eval_ids, group=data.groups[data.eval_ids], steps=data.steps[data.eval_ids])
        means = {}
        for label, key in (('cost', 'deletion_cost_student'), ('similarity', 'attention_proxy_student')):
            model = models[key]
            def logits(rows, clock, pool):
                return model(data.features(rows, clock, pool))
            fields = {}
            for index, history in enumerate(SPLITS):
                n = history-B
                rows = data.eval_ids[index*128:(index+1)*128]
                kept = greedy_memory(logits, rows, budget=B, steps=n)
                clock = torch.full_like(rows, n-1)
                out = data.metrics(rows, clock, kept)
                out.update(kept=kept, risk=(out['mse_3']+out['mse_6'])/2)
                # Compare to the legacy CPU feature construction and the original
                # predictor batching on a pair from each length. No cost tables.
                eps = evaluation[index*128:index*128+2]
                pool = torch.tensor([[0, 1, history-1]]*2, device=device)
                ref = np.stack([OnlineState(e.q, (0, 1, history-1), e.p[:e.q+1],
                                             e.actions[:e.q]).features() for e in eps])
                np.testing.assert_allclose(data.features(rows[:2], clock[:2], pool).cpu().numpy(),
                                           ref, atol=1e-6, rtol=1e-6)
                original = predict_selection(data.model, eps, kept[:2].tolist(), device)
                actual = data._predict(rows[:2], clock[:2], kept[:2])[0].cpu().numpy()
                np.testing.assert_allclose(actual, original, atol=1e-6, rtol=1e-6)
                for name, value in out.items():
                    fields.setdefault(label+'_'+name, []).append(value)
                means[f'{label}_{history}'] = {k:float(v.mean()) for k,v in out.items() if v.ndim == 1}
            scores.update({k:torch.cat(v) for k,v in fields.items()})
        dest = work/f'reference_{seed}.npz'
        write_npz(dest, **{k:v.cpu().numpy() for k,v in scores.items()})
        summary['seeds'][seed] = dict(source=source, predictor=assets.predictor_sha256[seed],
                                      means=means, sha256=file_hash(dest))
        print('Gate frozen replay', seed, means, flush=True)
        del data
    write_json(work/'reference.json', summary)
