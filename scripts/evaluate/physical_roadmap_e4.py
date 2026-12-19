"""E4 station-count and target-timing screens on existing physical development records."""
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import physical_qualification as q
import physical_qualification_stations as st
from physical_qualification_score import temporal_features


FORMATS = {'half16': (16, 16), 'half8': (8, 16), 'byte16': (16, 8), 'byte8': (8, 8), 'nibble16': (16, 4)}


def increments(row):
    p = row['observed'][:-4]
    a = row['commands'][:len(p)-1]
    out = np.zeros((len(p), 16))
    out[0, :3] = p[0]
    matrices = np.stack([q.basis(t) for t in p[:-1, 2]])
    trans = (matrices @ np.diff(p[:, :2], axis=0)[..., None]).squeeze(2)
    turn = q.sim.wrap(np.diff(p[:, 2]))
    offset = (matrices @ (a - p[:-1, :2])[..., None]).squeeze(2)
    motion = np.linalg.norm(trans, axis=1)+40*abs(turn)
    out[1:, 3:] = np.column_stack((trans, turn, turn[:, None]*trans, abs(trans), abs(turn),
                                   offset*motion[:, None]/256, offset*turn[:, None], motion))
    return out


def encode(x, bits):
    if bits == 16:
        return x.astype(np.float16)
    if bits == 8:
        return x.astype(np.uint8)
    z = x.astype(np.uint8)
    return (z[:, 0::2] << 4) | z[:, 1::2]


def decode(x, bits):
    if bits != 4:
        return x.astype(float)
    return np.stack((x >> 4, x & 15), axis=2).reshape(len(x), -1).astype(float)


def stream(deltas, width, bits, low, high):
    limit = 2**bits - 1
    scale = np.maximum((high[:width]-low[:width])/limit, 1.e-12)
    zero = np.clip(np.rint(-low[:width]/scale), 0, limit)

    def read(buf):
        z = decode(buf, bits)
        return z if bits == 16 else (z-zero)*scale

    def write(z):
        if bits < 16:
            z = np.clip(np.rint(z/scale)+zero, 0, limit)
        return encode(z, bits)

    buf = write(np.zeros((len(deltas), width)))
    if buf.nbytes != len(deltas)*width*bits//8:
        raise ValueError('State size mismatch')
    for step in range(deltas.shape[1]):
        buf = write(read(buf) + deltas[:, step, :width])
    if not np.isfinite(read(buf)).all() or not np.array_equal(buf, write(read(buf))):
        raise ValueError('Invalid stored code')
    book = {} if bits == 16 else dict(scale=scale.tolist(), zero=zero.tolist(), parameter_bytes=16*width)
    return read(buf), book


def standardized(z):
    h = z.copy()
    if len(h) == 16:
        h[11:15] /= h[15]+1.e-6
    return h


def features(row, state):
    p, a = row['observed'], row['commands']
    h = standardized(state)
    first = np.r_[q.basis(h[2]) @ (p[-1, :2]-h[:2]), q.sim.wrap(p[-1, 2]-h[2])]
    return np.r_[temporal_features(p[-4:], a[-4:])[0], first, h[3:]]


def pack_actions(ids):
    if ids.shape != (192, 5) or not ((0 <= ids) & (ids < 16)).all():
        raise ValueError('Expected five four-bit action IDs per query')
    code = encode(np.pad(ids, ((0, 0), (0, 1))), 4)
    unpacked = decode(code, 4)[:, :5].astype(int)
    np.testing.assert_array_equal(unpacked, ids)
    if code.nbytes != 3*len(ids):
        raise ValueError('Lookup exceeds three bytes per station')
    return unpacked


def train(features, labels, lookup=False):
    decisions, stats = [], []
    for seed in st.SEEDS:
        start = time.perf_counter()
        model = ExtraTreesRegressor(n_estimators=192, max_features=1., min_samples_leaf=2, n_jobs=1, random_state=seed)
        model.fit(features[:st.TRAIN], labels[:st.TRAIN].reshape(st.TRAIN, -1))
        fitted = time.perf_counter()
        predictions = model.predict(features[st.TRAIN:]).reshape(-1, 16, 5)
        ids = predictions.argmax(axis=1)
        if lookup:
            ids = pack_actions(ids)
        decisions.append(ids)
        stats.append(dict(seed=seed, fit_seconds=fitted-start, predict_seconds=time.perf_counter()-fitted,
                          output_bytes_per_station=predictions[0].nbytes))
    return np.stack(decisions), stats


def outcomes(ids, y):
    return np.stack([np.take_along_axis(y, arm[:, None, :], 1).squeeze(1) for arm in ids], axis=-1)


def screen(n, scores, gain, ceiling):
    families = 32 // n

    def paired(x):
        return q.bootstrap(x.reshape(families, -1))

    comparison = {}
    for name, x in scores.items():
        if name in FORMATS:
            width, bits = FORMATS[name]
            peak = width*bits*n//8
        elif name == 'lookup':
            peak = 32+3*n
        else:
            continue
        if peak > 64:
            continue
        comparison[name] = dict(peak_bytes=peak, outcomes_model_calls=n if name == 'lookup' else 1,
                                success=paired(x), by_seed=x.mean((0, 1)).tolist(),
                                ceiling_minus_control=paired(ceiling[..., None]-x),
                                early_half16_minus_control=paired(scores['half16']-x))
    return dict(families=families, distractor_pushes=3*(n-1), state_gain=paired(gain),
                factual_ceiling=paired(ceiling), full_minus_recent=paired(scores['full']-scores['recent']),
                early_target_half16=paired(scores['half16']), late_target=comparison,
                fails_headroom=any(v['ceiling_minus_control'][0] < .10 for v in comparison.values()))


def main():
    args = q.arguments()
    rows, plan, labels, _, _, intervention = st.data_and_tables(args)
    if plan['tolerance_degrees'] != 4 or not np.array_equal(plan['goals_degrees'], [-30, -15, 0, 15, 30]):
        raise ValueError('Different action success criteria')
    with np.load(args.work/'stations'/'stations_choices.npz') as src:
        frozen = {k: src[k] for k in ('full', 'recent', 'half')}
    labels_dev = labels[st.TRAIN:]
    scores = {k: outcomes(v, labels_dev) for k, v in frozen.items()}
    ceiling = labels_dev.max(1)
    gain = q.state_gains(intervention)[2]
    deltas = [increments(row) for row in rows]
    length = max(len(x) for x in deltas)
    deltas = np.stack([np.pad(x, ((0, length-len(x)), (0, 0))) for x in deltas])
    prefix = deltas[:st.TRAIN].cumsum(1)
    low, high = np.minimum(prefix.min((0, 1)), 0), np.maximum(prefix.max((0, 1)), 0)
    dest = args.base/'runs'/'roadmap_20261212'
    audit, codebooks, saved = {}, {}, {}
    for key, (width, bits) in FORMATS.items():
        z, codebooks[key] = stream(deltas, width, bits, low, high)
        x = np.stack([features(r, state) for r, state in zip(rows, z)])
        if key == 'half16':
            original = np.stack([st.streamed(r['observed'], r['commands'], True) for r in rows])
            np.testing.assert_array_equal(z, original)
            np.testing.assert_allclose(x, np.stack([st.inputs(r, 'half') for r in rows]), rtol=0., atol=1.e-10)
            ids = frozen['half']
            choices, audit['lookup'] = train(np.stack([standardized(item) for item in z]), labels, lookup=True)
            scores['lookup'] = outcomes(choices, labels_dev)
            saved['lookup'] = choices.tolist()
        else:
            ids, audit[key] = train(x, labels)
        scores[key] = outcomes(ids, labels_dev)
        saved[key] = ids.tolist()
        print(key, scores[key].mean(), 'seconds', audit.get(key, 'reused'))
    tests = {n: screen(n, scores, gain, ceiling) for n in (1, 2, 4, 8)}
    archive = json.loads((args.out/'stations_f1.json').read_text())
    for key, expected in [('state_gain', 'intervention_gain'), ('factual_ceiling', 'factual_ceiling'),
                          ('full_minus_recent', 'full_minus_recent')]:
        np.testing.assert_allclose(tests[2][key], archive[expected])
    half = json.loads((args.out/'stations_open.json').read_text())['open_loop']['by_arm']['half']['success']
    np.testing.assert_allclose(tests[2]['early_target_half16'], half)
    job = os.environ['SLURM_JOB_ID']
    details = args.work / f'e4_choices_{job}.json'
    with details.open('x') as f:
        json.dump(saved, f, allow_nan=False)
    result = dict(job=job, source=archive['source_sha256'], code=q.sha(Path(__file__)),
                  protocol=q.sha(dest/'physical_e4_protocol.md'), choices=q.sha(details), results=tests,
                  timing=audit, codebooks=codebooks, seeds=st.SEEDS)
    with (dest/f'e4_{job}.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(tests, indent=2))


if __name__ == '__main__':
    main()
