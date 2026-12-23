"""Frozen pickup input construction and control replay for the sealed physical bank."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import fetch_catalog_cost as original


FIT = original.gate.PROD
PANEL = original.gate.OUT / 'pickup_panel.json'
N = 64 * 128
SPLITS = {
    'prospective_development': (81500, 190812, 'fetch_deploy_cost_20261219'),
    'prospective_learned_evaluation': (82100, 190913, 'fetch_learned_20261219'),
}


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _audit(bank):
    receipt_path = bank.with_name('physical_receipt.json')
    info = json.loads(receipt_path.read_text())
    first, rng_seed, tag = SPLITS[info['split']]
    protocol = original.ROOT / 'runs' / tag / 'protocol.md'
    expected = dict(physical_checks_passed=True, n=64, joint_shots=16384, probes=2048,
                    repeats=128, exclusions=0, contact_mismatches=0, exits=0, calibration_exits=0,
                    seeds=list(range(first, first+64)), protocol=original.sha(protocol),
                    bank_bytes=bank.stat().st_size, sha256=original.sha(bank))
    if first == 82100:
        expected.update(disjoint_seeds=True, unique_and_disjoint_inputs={'state': 64, 'profiles': 64})
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f'Invalid {info["split"]} receipt field {key}')
    return info, rng_seed, original.sha(receipt_path)


def _sensor_and_branches(bank, seeds):
    with np.load(bank, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['seed'], seeds)
        trace, history = data['trace'], data['history']
        probes, starts = data['probe'], data['probe_start']
        if trace.shape != (64, 16, 16, 26, 18) or probes.shape != (64, 2, 16, 26, 18):
            raise ValueError('Unexpected pickup trace shape')
        for values in (trace, history, probes, starts, data['probe_impulse']):
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite physical observation')
        for role in range(2):
            xyz = slice(3+3*role, 6+3*role)
            observed = probes[:, role, :, -1, xyz] - starts[:, role, None, -1, xyz]
            np.testing.assert_array_equal(observed, data['probe_delta'][:, role])
        sensors = original.obs(data)
        displacement = trace[..., -1, 3:9] - history[:, None, None, -1, 3:9]
        np.testing.assert_array_equal(displacement[..., 3:], data['delta'])
        valid = data['contact'][..., 0] & ~data['violation']
        hit = valid & (np.abs(displacement[..., 0]-.28) <= .03) & (np.abs(displacement[..., 3]-.17) <= .03)
    return sensors, hit


def _constants():
    panel = json.loads(PANEL.read_text())
    with np.load(FIT / 'pickup.npz', allow_pickle=False) as calibrated:
        table, p, centers = (calibrated[k] for k in ('t', 'p', 'c'))
    np.testing.assert_array_equal(table, panel['model'])
    np.testing.assert_array_equal(p, panel['probabilities'])
    np.testing.assert_array_equal(centers, panel['center'])
    np.testing.assert_allclose(p.reshape(2, 16).sum(1), .5)
    shift, scale = np.array(panel['shift']), np.array(panel['scale'])
    if np.any(scale <= 0) or table.shape != (17, 17, 1) or centers.shape != (16, 2):
        raise ValueError('Unexpected frozen world model')
    return table, p, centers, shift, scale


def _inventories(sensors, hit, centers, shift, scale, seed):
    normalized = (sensors - shift) / scale
    symbol = ((normalized[..., None, :] - centers)**2).sum(-1).argmin(-1)
    order = np.random.default_rng(seed).random((64, 128, 2, 16)).argsort(-1)[..., :8]
    if np.any(np.diff(np.sort(order, axis=3), axis=3) == 0):
        raise ValueError('Repeated part in sampled inventory')
    code = np.take_along_axis(symbol[:, None], order, axis=3)
    x = (code.reshape(N, 16) + 16*np.arange(16)).astype(np.uint8)
    np.testing.assert_array_equal(x >> 4, np.broadcast_to(np.arange(16), x.shape))
    idx = np.arange(64)[:, None, None, None]
    y = hit[idx, order[:, :, 0, :, None], order[:, :, 1, None, :]].reshape(N, 64).astype(np.uint8)
    return x, y, order


def _actions(x, table, p):
    def choose(memory):
        return original.gate.combine(memory, table)[:, :, 0].argmax(1)

    actions = dict(full=choose(x), fifo=choose(x[:, -2:]), empty=choose(x[:, :0]))
    actions['recent'] = actions['empty'].copy()
    rng = np.random.default_rng(77114)
    sample = x[:, :2].copy()
    for j in range(2, 16):
        slot = rng.integers(j+1, size=len(x))
        admit = slot < 2
        sample[admit, slot[admit]] = x[admit, j]
    actions['reservoir'] = choose(sample)
    for name, plan in original.rules(table, p):
        retained = original.gate.retain(x, plan)
        if retained.dtype != np.uint8 or retained.nbytes != len(x)*2:
            raise ValueError(f'Invalid memory size for {name}')
        if name in ('coverage', 'peak', 'utility'):
            near_rank = original.original.near_scores(table[:16, :16, 0], p)[name]
            np.testing.assert_array_equal(retained, original.original.keep(x, table, near_rank))
        actions[name] = choose(retained)
    for seed in original.SEEDS:
        action, hidden = original.recurrent('pickup', seed, x)()
        if hidden.shape != (len(x), 2) or hidden.dtype != np.uint8:
            raise ValueError('Invalid GRU state')
        actions[f'gru{seed}'] = action
    for name, action in actions.items():
        if action.shape != (len(x),) or action.dtype.kind not in 'ui' or (action < 0).any() or (action >= 64).any():
            raise ValueError(f'Invalid command for {name}')
    return actions


def _pair_ceiling(x, y, table):
    # Hindsight access to all 120 retained pairs and their *measured* delivery outcomes.
    best = np.zeros(len(x), dtype=float)
    row = np.arange(len(x))
    for i, j in combinations(range(16), 2):
        action = original.gate.combine(x[:, [i, j]], table)[:, :, 0].argmax(1)
        np.maximum(best, y[row, action], out=best)
    return best


def check_hindsight_bound(controls, success, name='selector'):
    """Audit any raw two-record policy against the fixed-decoder hindsight bound."""
    hits = np.asarray(success)
    limit = controls['pair_oracle']
    if hits.shape[-1:] != limit.shape or not np.isfinite(hits).all():
        raise ValueError(f'Expected finite per-inventory results for {name}')
    if (hits < 0).any() or (hits > limit).any():
        raise ValueError(f'Hindsight pair bound violated by {name}')


@torch.inference_mode()
def make_inputs(bank_path):
    """Return only the pickup controller inputs, binary delivery matrix and scored controls."""
    path = Path(bank_path)
    info, seed, receipt_sha = _audit(path)
    table, p, centers, shift, scale = _constants()
    sensors, hit = _sensor_and_branches(path, info['seeds'])
    x, y, order = _inventories(sensors, hit, centers, shift, scale, seed)
    actions = _actions(x, table, p)
    row = np.arange(len(x))
    controls = {name: y[row, cmd].astype(float) for name, cmd in actions.items()}
    controls['gru'] = np.mean([controls[f'gru{s}'] for s in original.SEEDS], axis=0)
    controls['state'] = y.max(axis=1).astype(float)
    controls['pair_oracle'] = _pair_ceiling(x, y, table)
    if np.any(controls['pair_oracle'] > controls['state']):
        raise ValueError('Pair upper bound exceeds omniscient physical choice')
    for k in ('fifo', 'reservoir', 'dp', 'one_event', 'immediate', 'peak', 'coverage', 'utility'):
        check_hindsight_bound(controls, controls[k], k)
    diagnostics = dict(split=info['split'], protocol_sha256=info['protocol'], bank_sha256=info['sha256'],
                       physical_receipt_sha256=receipt_sha, first_fixture=info['seeds'][0],
                       last_fixture=info['seeds'][-1], fixtures=64, inventories_per_fixture=128,
                       inventory_seed=seed, reservoir_seed=77114, joint_launches=info['joint_shots'],
                       training_panel_sha256=original.sha(PANEL), model_sha256=original.sha(FIT / 'pickup.npz'),
                       gru_weights={str(s): original.sha(FIT / f'pickup_gru{s}.pt') for s in original.SEEDS},
                       x_sha256=_digest(x), y_uint8_sha256=_digest(y), order_int64_sha256=_digest(order),
                       actions_uint8_sha256={k: _digest(a.astype(np.uint8)) for k, a in actions.items()},
                       physical_ceiling='state uses the best actual pair of pucks among 64 commands',
                       fixed_decoder_ceiling='pair_oracle uses hindsight to maximize actual success across 120 retained sensor pairs',
                       recurrent='gru averages success over three independently trained two-byte GRUs',
                       no_history='recent follows the empty-table command, including the standard first-max tie break')
    return x, y, controls, diagnostics
