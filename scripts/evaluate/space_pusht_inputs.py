"""Frozen original PushT reader for the two-slot SPACE comparison.

At clock t the recent window is [t-3, t]. Frame t-4 leaves it and joins the
previously retained pair. The first overflow is at t=6 with pool (0, 1, 2).
Each frame k is paired with command max(k-1, 0) in the archived reader.
Only the reader gets the planned commands [t, t+12). Its two outputs are
coefficients of changes from the current embedding at +6 and +12.

Indices are global rows of the existing train/development pack. q is an
iteration bound. IDs and family labels are for reporting only. Future
targets are read separately from the prediction path. Neither cue labels
nor physical classes are loaded.
"""
import hashlib
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F

P = F.P
FIRST = F.FIRST


def _indices(value):
    a = np.asarray(value)
    if a.dtype.kind not in 'iu':
        raise TypeError('Expected integer indices')
    return a.astype(np.int64, copy=False)


class Stream:
    def __init__(self, data_root, work, version, seed, device):
        if version not in ('v5b', 'v5c') or seed not in (17, 29, 43):
            raise ValueError('Unknown PushT reader')
        if (FIRST, P.R, P.B, P.RANK, tuple(P.HORIZONS)) != (6, 4, 2, 128, (6, 12)):
            raise ValueError('Unexpected PushT reader interface')
        self.device = torch.device(device)
        self.pack = Path(work) / version / f'seed_{seed}' / 'pack.npz'
        corpus = F.VERSIONS[version]['corpus']
        checkpoint = Path(data_root) / (corpus + '-ijepa') / 'predictors' / f'seed_{seed}.pt'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        with np.load(self.pack, allow_pickle=False) as pack:
            if str(pack['predictor_sha256'].item()) != digest:
                raise ValueError('Pack and reader checkpoints differ')
            split = pack['split']
            self.train = np.flatnonzero(split == 'train')
            self.val = np.flatnonzero(split == 'validation')
            self.q = _indices(pack['q'])
            self.dim = int(pack['dim'].item())
            self._inputs = {k: torch.as_tensor(pack[k], device=self.device)
                            for k in ('p', 'actions')}
        n = len(split)
        if (n, len(self.train), len(self.val)) != (2976, 2880, 96):
            raise ValueError('Unexpected original split')
        if self.q.shape != (n,) or self.q.min() < FIRST:
            raise ValueError('Bad episode clocks')
        width = int(self.q.max()) + 1
        if (self._inputs['p'].shape != (n, width, P.RANK) or
                self._inputs['actions'].shape != (n, width + max(P.HORIZONS), 2)):
            raise ValueError('Pack dimensions do not match the reader')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self._reader = P.Predictor()
        self._reader.load_state_dict(state['model'])
        self._reader.to(self.device).eval().requires_grad_(False)
        self.meta = dict(variant=version, reader=int(seed), reader_sha256=digest,
                         checkpoint=str(checkpoint), pack=str(self.pack), train=len(self.train),
                         validation=len(self.val), horizons=list(P.HORIZONS),
                         first_overflow=FIRST, recent=P.R, slots=P.B, dim=self.dim,
                         torch=str(torch.__version__), device=str(self.device))

    @cached_property
    def ids(self):
        with np.load(self.pack, allow_pickle=False) as pack:
            ids = pack['id']
        if len(np.unique(ids)) != len(self.q):
            raise ValueError('Duplicate episode IDs')
        return ids

    @cached_property
    def family(self):
        with np.load(self.pack, allow_pickle=False) as pack:
            family = pack['family']
        if np.intersect1d(family[self.train], family[self.val]).size:
            raise ValueError('Overlapping training and development families')
        for ix, size in ((self.train, 960), (self.val, 32)):
            _, counts = np.unique(family[ix], return_counts=True)
            if len(counts) != size or np.any(counts != 3):
                raise ValueError('Expected three siblings per family')
        return family

    @cached_property
    def _targets(self):
        with np.load(self.pack, allow_pickle=False) as pack:
            return {k: torch.as_tensor(pack[k], device=self.device)
                    for k in ('y', 'squared', 'gram')}

    def _batch(self, rows, t):
        rows = _indices(rows)
        if rows.ndim != 1 or not len(rows) or np.any((rows < 0) | (rows >= len(self.q))):
            raise IndexError('Invalid episode rows')
        clocks = np.broadcast_to(_indices(t), rows.shape)
        if np.any((clocks < FIRST) | (clocks > self.q[rows])):
            raise IndexError('Clock outside episode')
        return rows, clocks

    def _history(self, key, rows, idx, t):
        rows, clocks = self._batch(rows, t)
        idx = _indices(idx)
        if idx.ndim not in (1, 2) or len(idx) != len(rows):
            raise ValueError('Expected [batch] or [batch, items] indices')
        latest = clocks - int(key == 'actions')
        if idx.ndim == 2:
            rows, latest = rows[:, None], latest[:, None]
        if np.any((idx < 0) | (idx > latest)):
            raise IndexError('Requested observations or commands outside the prefix')
        return self._inputs[key][torch.tensor(rows, device=self.device),
                                 torch.tensor(idx, device=self.device)].cpu().numpy()

    def obs(self, rows, idx, t):
        return self._history('p', rows, idx, t)

    def actions(self, rows, idx, t):
        return self._history('actions', rows, idx, t)

    @torch.inference_mode()
    def predict(self, rows, t, pairs):
        """[batch, (candidates,), 2] pairs to [batch, (candidates,), 2, 128]."""
        rows, clocks = self._batch(rows, t)
        pairs = _indices(pairs)
        if pairs.ndim not in (2, 3) or len(pairs) != len(rows) or pairs.shape[-1] != 2 or not pairs.size:
            raise ValueError('Expected one or more frame pairs per episode')
        shape = pairs.shape[:-1]
        flat = np.sort(pairs.reshape(-1, 2), axis=-1)
        times = np.repeat(clocks, len(flat) // len(rows))
        if np.any((flat[:, 0] < 0) | (flat[:, 0] == flat[:, 1]) | (flat[:, 1] > times - P.R)):
            raise IndexError('Need two distinct historical slots outside the recent window')
        rr = torch.as_tensor(np.repeat(rows, len(flat) // len(rows)), device=self.device)
        tt = torch.as_tensor(times, device=self.device)
        kept = torch.as_tensor(flat, device=self.device)
        outputs = []
        for start in range(0, len(rr), 8192):
            s = slice(start, start + 8192)
            pr, slots, plan = F.reader_input(self._inputs, rr[s], tt[s], kept[s])
            outputs.append(self._reader(pr, slots, pr.new_ones((len(pr), P.B)), plan))
        return torch.cat(outputs).reshape(*shape, len(P.HORIZONS), P.RANK).cpu().numpy()

    @torch.inference_mode()
    def loss(self, rows, t, coeff):
        """Offline observed-future MSE per candidate and horizon, in original coordinates."""
        rows, clocks = self._batch(rows, t)
        coeff = np.asarray(coeff, dtype=np.float32)
        if (coeff.ndim not in (3, 4) or coeff.shape[0] != len(rows)
                or coeff.shape[-2:] != (len(P.HORIZONS), P.RANK) or not coeff.size):
            raise ValueError('Expected one forecast trajectory per pair')
        count = coeff.shape[1] if coeff.ndim == 4 else 1
        rr = torch.as_tensor(np.repeat(rows, count), device=self.device)
        tt = torch.as_tensor(np.repeat(clocks, count), device=self.device)
        z = torch.as_tensor(coeff.reshape(-1, len(P.HORIZONS), P.RANK), device=self.device)
        return F.mse(self._targets, rr, tt, z, self.dim).reshape(coeff.shape[:-1]).cpu().numpy()

    def validate(self):
        """Compare first, middle and last overflow examples to the archived training tables."""
        last = int(self.q[self.train].max())
        errors = []
        for t in sorted({FIRST, (FIRST + last) // 2, last}):
            rows = self.train[self.q[self.train] >= t][:8]
            arrival = t - P.R
            pairs = np.tile([[0, 1], [0, arrival], [arrival-1, arrival]], (len(rows), 1, 1))
            coeff = self.predict(rows, t, pairs)
            actual = self.loss(rows, np.full_like(rows, t), coeff)
            saved = torch.load(self.pack.parent / 'costs' / f'{t}.pt',
                               map_location='cpu', weights_only=True)
            col = F.pair_id(pairs[..., 0], pairs[..., 1])
            reference = saved.numpy()[rows[:, None], col]
            np.testing.assert_allclose(actual, reference, atol=5e-5, rtol=0.)
            errors.extend(np.abs(actual-reference).ravel().tolist())
        return dict(horizon_checks=len(errors), max_abs_error=max(errors))


def load(data_root, work, version, seed, device='cpu'):
    return Stream(data_root, work, version, seed, device)
