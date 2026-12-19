"""Re-execute a causal memory controller with online access to tap feedback."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_extension as score

X, S, L = score.X, score.S, score.L
OUT = X.OUT


def update(model, memory, token):
    if len(memory) < 2:
        return [*memory, token]
    pool = np.asarray([*memory, token], dtype=np.uint8)
    forecast = model.predict(pool[None])[0]
    pairs = pool[[[1, 2], [0, 2], [0, 1]]]
    choices = model.predict(pairs).argmax(1)
    utilities = forecast[choices, np.arange(15)].mean(1)
    return pairs[utilities.argmax()].tolist()


def live(row, sibling, e, training, model, edges, observations, targets):
    state = row['state']
    start = row['recent'][sibling]
    track = row['mu'][sibling]
    X.M.restore(e, state, start, track, row['insert'][sibling])
    memory = []
    for k, speed in enumerate(row['ids']):
        S.P.track(e, start[3], track)
        actual = L.shot(e, state, L.SPEEDS[speed])
        np.testing.assert_array_equal(actual['trace'], row['probes'][sibling, k])
        displacement = actual['trace'][-1, 3:6] - start[3:]
        octile = np.searchsorted(edges[:, speed], displacement[0], side="right")
        token = int(16*speed + 2*octile + (displacement[1] >= 0))
        memory = update(model, memory, token)
    np.testing.assert_array_equal(memory, observations)
    goal = (int(row['seed']) + sibling) % 15
    decision = None
    def feedback(t, history, unused):
        nonlocal decision
        if t < X.TICKS:
            return X.AMPLITUDE
        if t == X.TICKS:
            seen = np.asarray(history[-4:])[:, :6]
            d = score.fit.neighbor_distance(training, seen[None], 'response_motion')
            decision = int(model.predict(np.asarray(memory)[None], d)[0, :, goal].argmax())
        return S.motion(X.TAP, decision)[t]
    S.P.track(e, start[3], track)
    delivery = L.shot(e, state, 0., feedback=feedback)
    assert decision == targets[goal]
    np.testing.assert_array_equal(delivery['trace'], row['trace'][sibling, decision])
    return [int(row['seed']), sibling, goal, decision]


def main():
    start = perf_counter()
    freeze = json.loads((OUT / 'calibration.json').read_text())
    assert freeze['inputs'] == score.hashes()
    a, obs = score.training()
    model = score.Decoder(a, obs['y'], freeze['selected'])
    edges = np.quantile(a['dx'].reshape(-1, 16), np.arange(1, 8)/8, axis=0)
    report = json.loads((OUT / 'scores.json').read_text())
    matched = dict(np.load(X.BUILD / 'matched.npz'))
    chosen = report['matched']['records']['causal']
    e = L.env()
    e.reset(seed=0)
    results = []
    for i in range(48):
        row = {key: item[i] for key, item in matched.items()}
        for j in range(9):
            idx = i*9 + j
            results.append(live(row, j, e, obs['recent'], model, edges,
                                chosen['memory'][idx], chosen['actions'][idx]))
        if (i+1) % 8 == 0:
            print(i+1, perf_counter()-start, flush=True)
    with (OUT/'live.json').open('x') as f:
        json.dump(dict(exact_replays=results, seconds=perf_counter()-start, trials=432*9,
                       forecast_calls=model.calls, script=L.sha(Path(__file__)),
                       design=L.sha(OUT/'replay.md'), scores=L.sha(OUT/'scores.json')), f)


if __name__ == '__main__':
    main()
