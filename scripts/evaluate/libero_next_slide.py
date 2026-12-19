"""Replay the sealed loaded fixtures with lower plate traction."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import libero_next_collect as src

OUT = src.OUT
sha = src.f.sha
SLIDE = ((.04, .08), (.04, 1.10))


def load(run, seed):
    parent = OUT / 'families' / f'seed_{seed}.json'
    rec = json.loads(parent.read_text())
    assert rec['source'] == sha(Path(src.__file__)) and rec['seed'] == seed
    assert rec['protocol'] == sha(OUT / 'protocol.md')
    saved = src.WORK / f'state_{seed}.npz'
    assert sha(saved) == rec['hash'] and rec['meta']['model'] == run.meta['model']
    with np.load(saved, allow_pickle=False) as z:
        run.model.body_pos[:] = z['body_pos']
        run.model.body_quat[:] = z['body_quat']
        state = z['snapshot'], z['gripper']
    return parent, rec, state


def collect(run, seed):
    before, started = run.count, time.monotonic()
    parent, rec, state = load(run, seed)
    result = []
    for a, b in SLIDE:
        run.change(a, b)
        run.restore(state)
        history = rec['episodes'][0]['recent']
        assert run.read() == history[-1][0]
        probes = [run.transit(state, x) for x in src.PROBES]
        trials = [run.transit(state, x) for x in src.ACTIONS]
        assert trials[0] == run.transit(state, src.ACTIONS[0])
        result.append(dict(pair=[a, b], recent=history, probes=probes, trials=trials, repeated_id=0))
    packet = dict(seed=seed, source=sha(Path(__file__)), protocol=sha(OUT / 'slide_protocol.md'),
                  parent=sha(parent), episodes=result, steps=run.count-before, seconds=time.monotonic()-started)
    with (OUT / 'slide' / f'seed_{seed}.json').open('x') as file:
        file.write(json.dumps(packet, separators=(',', ':'), allow_nan=False)+'\n')
    print(seed, packet['steps'], round(packet['seconds'], 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run = src.Tray()
    try:
        for seed in (*src.FIT, *src.VAL)[args.part::2]:
            if not (OUT / 'slide' / f'seed_{seed}.json').exists():
                collect(run, seed)
    finally:
        run.env.close()


if __name__ == '__main__':
    main()
