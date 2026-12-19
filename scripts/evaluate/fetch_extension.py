"""Match active tap observations by intervening only on the downstream FetchSlide surface."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate import physical_fetch_servo as S

L, M = S.L, S.M
OUT = L.ROOT / 'runs/fetch_extension_20261214'
BUILD = L.ROOT / 'build/fetch_extension_20261214'
TAP = 2
AMPLITUDE, TICKS = S.TAPS[TAP]
SOURCE = S.WORK / 'executions.npz'


def probe_ids(sequence):
    sequence = np.asarray(sequence)
    assert np.all(np.sort(sequence, axis=-1) == np.arange(16))
    return sequence[L.SPEEDS[sequence] != AMPLITUDE].reshape(*sequence.shape[:-1], 15)[..., :8]


def task(row):
    e = L.env()
    e.reset(seed=0)
    coeff = row["mu"].copy()
    coeff[:, 0] = coeff[0, 0]
    assert np.all(coeff.reshape(3, 3, 3) == coeff[::3, None])
    initial = row["state"]
    ids = probe_ids(row["sequence"])
    motions = [S.motion(TAP, k) for k in range(16)]
    branches, probes = [], []
    for j, (track, delta) in enumerate(zip(coeff, row["insert"])):
        recent = row["recent"][j]
        M.restore(e, initial, recent, track, delta)
        def run(commands):
            S.P.track(e, recent[3], track)
            return L.shot(e, initial, 0., feedback=lambda t, *_: commands[t])
        samples = []
        for k in ids:
            S.P.track(e, recent[3], track)
            shot = L.shot(e, initial, L.SPEEDS[k])
            if j < 3:
                np.testing.assert_array_equal(shot["trace"], row["trace"][j, k])
            samples.append(shot["trace"])
        probes.append(samples)
        items = []
        for k, commands in enumerate(motions):
            shot = run(commands)
            d = np.linalg.norm(shot["end"][:3] - recent[3:] - S.GOALS, axis=-1)
            shot.update(distance=d, success=(d < .05) & ~np.bool_(shot["violation"]))
            if j < 3:
                np.testing.assert_array_equal(shot["trace"], row["servo"][j, k])
            items.append(shot)
        k = (int(row["seed"]) + j) % 16
        M.restore(e, initial, recent, track, delta)
        np.testing.assert_array_equal(run(motions[k])["trace"], items[k]["trace"])
        branches.append(L.stack(items))
    result = L.stack(branches)
    verify_taps(result["trace"], row["recent"])
    return dict(**result, probes=np.array(probes), ids=ids, seed=row["seed"], mu=coeff,
                recent=row["recent"], insert=row["insert"], state=initial)


def verify_taps(trace, recent):
    assert trace.shape[:3] == (9, 16, 26)
    tap = trace[:, :, :TICKS]
    assert np.all(tap == tap[:, :1])
    assert np.all(tap == np.tile(tap[:3], (3, 1, 1, 1)))
    assert np.all(tap[..., -1] == AMPLITUDE)
    assert np.all(tap[..., 3] - recent[:, None, None, 3] < .155)
    assert np.all(recent == recent[:1])


def original():
    rule = json.loads((L.OUT / "servo_rule.json").read_text())
    result = json.loads((L.OUT / "servo_results.json").read_text())
    assert rule["tap"] == TAP and result["rule"] == L.sha(L.OUT / "servo_rule.json")
    assert result["data"] == L.sha(SOURCE)
    return dict(np.load(SOURCE, allow_pickle=False))


def main():
    started = perf_counter()
    bank, servo = S.source("dev"), original()
    np.testing.assert_array_equal(bank['seed'], servo['seed'])
    runs = [dict(**S.subset(bank, i), sequence=bank['sequence'][i], servo=servo['trace'][i])
            for i in range(48)]
    assert [int(x["seed"]) for x in runs] == list(range(23300, 23348))
    rows = []
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i, result in enumerate(workers.map(task, runs), 1):
            rows.append(result)
            if i % 8 == 0:
                print(i, round(perf_counter() - started, 1), flush=True)
    data = L.stack(rows)
    assert all(np.isfinite(x).all() for x in data.values())
    path = BUILD / 'matched.npz'
    with path.open("xb") as f:
        np.savez_compressed(f, **data)
    files = (OUT / "protocol.md", L.WORK / "load_dev.npz", SOURCE, Path(__file__),
             Path(S.__file__), Path(M.__file__), Path(S.P.__file__), Path(L.__file__))
    receipt = dict(sources={str(x.relative_to(L.ROOT)): L.sha(x) for x in files},
                   data=L.sha(path), family_seeds=data["seed"].tolist(), probes=432*8,
                   continuations=432*16, repeats=432, active_steps=432*25*26,
                   seconds=perf_counter()-started)
    with (OUT / "bank.json").open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
