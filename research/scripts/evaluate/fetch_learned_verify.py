"""Replay live calibration, two-byte retention and one irrevocable delivery per policy.

Use the first inventory of every evaluation fixture. These are deterministic
replication checks of scored trials, never additional independent observations.
"""
import argparse
from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
import torch

from scripts.evaluate import fetch_learned_inputs as prep
from scripts.evaluate import fetch_pairing_grades as catalog
from scripts.train_scorer import fetch_learned as fit


OUT, WORK = fit.OUT, fit.WORK
REPORT = OUT / 'physical_verification.json'
ARMS = ('warm_exact_regret', 'warm_exact_brier', 'warm_sample4', 'warm_sample40')
SURVIVE = np.array([[1, 2], [0, 2], [0, 1]])


def check(condition, description):
    if not condition:
        raise ValueError(description)


def identical(actual, expected, label):
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), label)


def locked_files(lock_sha):
    if REPORT.exists():
        raise FileExistsError(REPORT)
    path = OUT / 'lock.json'
    check(fit.digest(path) == lock_sha, 'Wrong lock')
    lock = json.loads(path.read_text())
    for name, digest in lock['files'].items():
        check(fit.digest(name) == digest, f'Locked file changed: {name}')
    scores = json.loads((OUT / 'results.json').read_text())
    check(lock['seeds'] == list(fit.SEEDS) and scores['lock'] == lock_sha, 'Lock disagreement')
    check(lock['rival'] == scores['rival'], 'Rival disagreement')
    actions = OUT / 'actions.npz'
    check(fit.digest(actions) == scores['actions'], 'Actions changed')
    check(fit.digest(OUT / 'physical_receipt.json') == fit.digest(WORK / 'physical_receipt.json'),
          'Bank receipt changed')
    return WORK / 'bank.npz', actions, lock['rival']


def models(rival):
    controllers = {}
    weights = {}
    for arm in dict.fromkeys((*ARMS, rival)):
        for seed in fit.SEEDS:
            tag = f'{arm}_{seed}'
            meta = json.loads((OUT / 'fits' / f'{tag}.json').read_text())
            digest = fit.digest(WORK / 'fits' / f'{tag}.pt')
            check(digest == meta['weights_sha256'] and meta['source'] == fit.digest(fit.__file__),
                  f'Changed model: {tag}')
            weights[tag] = digest
            controllers[tag] = fit.load_model(arm, seed)
    return controllers, weights


def byte_features(centers):
    token = np.arange(256, dtype=np.uint8)
    symbol = token & 15
    lookup = np.column_stack((np.eye(16)[symbol], centers[symbol],
                              (token >> 4) / 7.5 - 1., (token >> 7) * 2. - 1.)).astype(np.float32)
    identical(lookup, fit.decode(token, centers), 'Byte decoder disagreement')
    return torch.from_numpy(lookup)


def retain(memory, incoming, step, model, lookup, dp):
    pool = np.append(memory, incoming)
    if step < 2:
        return pool
    check(pool.dtype == np.uint8 and pool.size == 3, 'Invalid candidate pool')
    if model is None:
        level = (pool & 15) + 16 * (pool >> 7)
        a, b = level[SURVIVE].T
        drop = int(dp[step-2][a, b].argmax())
    else:
        candidates = lookup[torch.from_numpy(pool.astype(np.int64))]
        drop = int(model(candidates, step).argmax().item())
    return pool[SURVIVE[drop]]


def command(memory, table):
    check(memory.dtype == np.uint8 and memory.shape == (2,) and memory[0] >> 4 < memory[1] >> 4,
          'Invalid terminal byte budget or inventory addresses')
    grid = np.full(16, 16)
    grid[memory >> 4] = memory & 15
    return int(table[grid[:8, None], grid[None, 8:], 0].argmax())


def probe(env, seed, inventory, profiles, ref, models, constants):
    table, centers, shift, scale, lookup, dp = constants
    memories = {name: np.empty(0, dtype=np.uint8) for name in models}
    transcript = np.empty(16, dtype=np.uint8)
    effort = 0.
    for side in (0, 1):
        state, history = catalog.M.fixture(env, seed, side)
        identical(history, ref['probe_start'][side], 'Initial calibration history')
        xyz = slice(3+3*side, 6+3*side)
        for position, part in enumerate(inventory[side]):
            trace, impulse = catalog.B.calibrate(env, side, state, history, profiles[side, part])
            delta = trace[-1, xyz] - history[-1, xyz]
            violation = catalog.B.exits(env, trace[:, xyz])
            for key, live in [('probe', trace), ('probe_impulse', impulse),
                              ('probe_delta', delta), ('probe_exit', violation)]:
                identical(live, ref[key][side, part], f'{key} at {seed}/{side}/{part}')
            observation = np.log(np.maximum(.001, [delta[0], impulse[0]]))
            symbol = int(((centers - (observation-shift)/scale)**2).sum(1).argmin())
            step = 8*side + position
            incoming = np.uint8(step*16 + symbol)
            for name, model in models.items():
                memories[name] = retain(memories[name], incoming, step, model, lookup, dp)
            transcript[step] = incoming
            effort += float(trace[:, -1] @ trace[:, -1])
    actions = {name: command(memory, table) for name, memory in memories.items()}
    return transcript, memories, actions, effort


def deliveries(env, seed, inventory, profiles, ref, actions):
    state, history = catalog.M.fixture(env, seed)
    identical(state, ref['state'], 'Delivery state')
    identical(history, ref['history'], 'Delivery history')
    flags = catalog.M.monitored(env)
    rows = {}
    try:
        for action in sorted(set(actions.values())):
            a, b = divmod(action, 8)
            i, j = inventory[0, a], inventory[1, b]
            catalog.M.set_physics(env, profiles[[0, 1], [i, j]])
            flags[:] = False
            trace, start = catalog.M.shot(env, state, .85)
            identical(start, history[-1], 'Restored launch pose')
            violation = catalog.B.exits(env, trace[:, 3:9].reshape(-1, 2, 3))
            effort = (trace[:, -1]**2).sum()
            delta = trace[-1, 3:9] - start[3:9]
            for key, live in [('trace', trace), ('contact', flags), ('violation', violation),
                              ('effort', effort), ('delta', delta[3:])]:
                identical(live, ref[key][i, j], f'{key} at {seed}/{i}/{j}')
            ok = flags[0] and not violation and abs(delta[0]-.28) <= .03 and abs(delta[3]-.17) <= .03
            rows[action] = dict(parts=[int(i), int(j)], near_dx=float(delta[0]), far_dx=float(delta[3]),
                                contacts=flags.tolist(), violation=bool(violation),
                                effort=float(effort), success=int(ok))
    finally:
        del env._mujoco_step
    return rows


def reference(path, smoke, networks, constants):
    with np.load(path, allow_pickle=False) as data:
        if not smoke:
            return {k: data[k] for k in data.files if k in ('x', 'y') or k.endswith(('_memory', '_action'))}
        table, _, _, _, lookup, dp = constants
        x = data['x']
        ref = dict(x=x, y=data['outcomes'], dp_action=data['dp'],
                   dp_memory=prep.original.gate.retain(x, dp))
        for tag, model in networks.items():
            memory = fit.deploy(model, x, lookup)
            ref[tag+'_memory'] = memory
            ref[tag+'_action'] = fit.forecast(memory, table).argmax(1).astype(np.uint8)
        return ref


@torch.inference_mode()
def verify(lock_sha):
    started = perf_counter()
    smoke = lock_sha is None
    if smoke:
        path = prep.original.WORK / 'bank.npz'
        actions_path = prep.original.OUT / 'pickup_actions.npz'
        rival = 'warm_rank'
    else:
        path, actions_path, rival = locked_files(lock_sha)
    receipt, rng_seed, receipt_sha = prep._audit(path)
    check(receipt['seeds'][0] == (81500 if smoke else 82100), 'Wrong physical split')
    for key, module in [('source', catalog), ('base', catalog.M),
                        ('calibration', catalog.B), ('launcher', catalog.L)]:
        check(receipt[key] == fit.digest(module.__file__), f'Changed simulator component {key}')
    check(receipt['mujoco'] == catalog.M.mj.__version__, 'MuJoCo version changed')
    table, p, centers, shift, scale = prep._constants()
    dp = next(prep.original.rules(table, p))[1]
    constants = table, centers, shift, scale, byte_features(centers), dp
    networks, weights = models(rival)
    reference_data = reference(actions_path, smoke, networks, constants)
    controllers = dict(networks, dp=None)
    count = 1 if smoke else 64
    order = np.random.default_rng(rng_seed).random((64, 128, 2, 16)).argsort(-1)[:, 0, :, :8]
    with np.load(path, allow_pickle=False) as data:
        physical = {k: data[k][:count] for k in data.files}
    env = catalog.M.env()
    records = []
    calibration_effort = 0.
    simulation_start = perf_counter()
    for index, seed in enumerate(receipt['seeds'][:count]):
        row = 128*index
        ref = {k: v[index] for k, v in physical.items()}
        check(seed == ref['seed'], 'Wrong fixture order')
        profiles = catalog.STOCK[None] * np.random.default_rng(seed+140633).uniform(.97, 1.03, (2, 16, 2))
        identical(profiles, ref['profiles'], 'Manufacturing tolerances')
        tokens, memories, actions, effort = probe(env, seed, order[index], profiles, ref, controllers, constants)
        calibration_effort += effort
        branches = deliveries(env, seed, order[index], profiles, ref, actions)
        identical(tokens, reference_data['x'][row], f'Live sensor tokens at {seed}')
        for tag, action in actions.items():
            identical(memories[tag], reference_data[tag+'_memory'][row], f'Retained bytes at {seed}/{tag}')
            check(action == reference_data[tag+'_action'][row], f'Command at {seed}/{tag}')
            check(branches[action]['success'] == reference_data['y'][row, action], f'Score at {seed}/{tag}')
        records.append(dict(fixture=seed, row=row, actions=actions, deliveries=branches))
    elapsed = perf_counter() - simulation_start
    distinct = [b for record in records for b in record['deliveries'].values()]
    probes = count*16
    commands = count*len(controllers)
    ticks = 26*(probes+len(distinct)) + 3*6*count
    return dict(
        role='Deterministic verification on the first inventory per fixture. No additional independent trials.',
        task='Modified FetchSlide, one irreversible pair command followed by a fixed open-loop launch.',
        sharing='Probes shared across policies. Identical pair choices executed once per fixture from reset.',
        split=receipt['split'], fixture_count=count, inventory_index=0, rival=rival, seeds=list(fit.SEEDS),
        verification='Bitwise agreement on measured responses, state, traces and retained bytes. Commands and scores identical.',
        lock_sha256=lock_sha, actions_sha256=fit.digest(actions_path), physical_receipt_sha256=receipt_sha,
        source_sha256=fit.digest(__file__), weights_sha256=weights, bank_sha256=receipt['sha256'],
        mujoco=catalog.M.mj.__version__, numpy=np.__version__, torch=torch.__version__,
        bytes_per_controller=2, probes_per_inventory=16, irreversible_choices_per_controller_per_inventory=1,
        logical_commands=commands, repeated_commands_reused=commands-len(distinct),
        executed_deliveries=len(distinct), executed_probes=probes,
        live_scores_matched=commands, live_probe_traces_matched=probes, live_delivery_traces_matched=len(distinct),
        neural_forward_calls=count*14*len(networks), dp_decisions=count*14,
        contacts=np.sum([v['contacts'] for v in distinct], axis=0).tolist(),
        contact_order=['puck-puck', 'far-other', 'near-other'], delivery_exits=sum(v['violation'] for v in distinct),
        effort_units='Sum of squared normalized input per action tick, not physical energy',
        probe_effort=calibration_effort, delivery_effort=sum(v['effort'] for v in distinct),
        interaction_scope='Verification only. Counts include fixture settling and exclude environment construction.',
        action_ticks_per_launch=26, settling_ticks=3*6*count, total_env_steps=ticks,
        substeps_per_env_step=int(env.n_substeps), mujoco_substeps=ticks*int(env.n_substeps),
        simulated_seconds=float(ticks*env.dt), simulation_and_checks_seconds=elapsed,
        wall_seconds=perf_counter()-started, finished_utc=datetime.now(timezone.utc).isoformat(),
        records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-existing', action='store_true', help='Only fixture 81500, no new bank access.')
    mode.add_argument('--lock-sha256', help='Verify the already locked and scored replay.')
    args = parser.parse_args()
    fit.configure()
    report = verify(args.lock_sha256)
    if not args.smoke_existing:
        with REPORT.open('x') as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write('\n')
    print({k: report[k] for k in ['split', 'fixture_count', 'logical_commands', 'executed_deliveries',
                                  'executed_probes', 'total_env_steps', 'wall_seconds']})
