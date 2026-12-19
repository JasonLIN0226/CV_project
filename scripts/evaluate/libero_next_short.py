"""Controlled 16-motion menu revision to restore short-range reachability."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import libero_next_collect as src
from scripts.evaluate import libero_next_slide as slide

OUT, sha = src.OUT, src.f.sha
NEW = [(h,c,n-3) for h,c,n in src.PROFILES]


def collect(run,seed):
    before, started = run.count, time.monotonic()
    parent, rec, state = slide.load(run,seed)
    slow = OUT / 'slide' / parent.name
    addition = json.loads(slow.read_text())
    assert addition['parent'] == sha(parent)
    rows = []
    for episode in addition['episodes'] + rec['episodes'][:2]:
        run.change(*episode['pair'])
        run.restore(state)
        assert run.read() == episode['recent'][-1][0]
        trials = [run.transit(state, motion) for motion in NEW]
        assert trials[0] == run.transit(state,NEW[0])
        for i, new in enumerate(trials):
            for old in episode['trials'][i*4:i*4+3]:
                for key in ('drive','trace'):
                    assert new[key][:NEW[i][2]] == old[key][:NEW[i][2]]
        rows.append(dict(pair=episode['pair'], trials=trials, repeated=0))
    result = dict(seed=seed, actions=NEW, parent=sha(parent), slide=sha(slow), source=sha(Path(__file__)),
                  protocol=sha(OUT / 'short_protocol.md'), rows=rows, steps=run.count-before,
                  seconds=time.monotonic()-started)
    with (OUT / 'short' / parent.name).open('x') as dst:
        dst.write(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(seed,result['steps'],round(result['seconds'],2),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part',type=int,choices=(0,1),required=True)
    args = parser.parse_args()
    run = src.Tray()
    try:
        for seed in (*src.FIT,*src.VAL)[args.part::2]:
            if not (OUT / 'short' / f'seed_{seed}.json').exists():
                collect(run,seed)
    finally:
        run.env.close()


if __name__=='__main__':
    main()
