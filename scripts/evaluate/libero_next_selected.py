"""Replay every action deployed by primary controllers on the revised menu."""
import argparse
import json
from pathlib import Path

from scripts.evaluate import libero_next_short_score as short
from scripts.evaluate import libero_next_slide as slide

src, OUT, sha = short.src, short.OUT, short.sha


def main(part):
    p = OUT/'short_results.json'
    b = OUT/'bit.json'
    policies = json.loads(p.read_text())['results']['success']['act']
    policies['bit'] = json.loads(b.read_text())['short']['decision']['decisions']
    actions = [(z,c,n+j) for z,c,n in src.PROFILES for j in (-3,0,3,6)]
    run = src.Tray()
    verified = {}
    launched = run.count
    try:
        for seed in list(src.VAL)[part::2]:
            _,_,state = slide.load(run,seed)
            rows = short.read(seed)[0]
            for j,row in enumerate(rows):
                idx = 4 * (seed-min(src.VAL)) + j
                run.change(*row['pair'])
                chosen = sorted({a for name, pred in policies.items() for a in pred[idx]})
                for a in chosen:
                    assert run.transit(state,actions[a]) == row['trials'][a]
                verified[idx] = chosen
            print(seed, len(verified), run.count-launched,flush=True)
    finally:
        run.env.close()
    data = dict(source=sha(Path(__file__)), study=sha(p), bit=sha(b), part=part, cases=verified,
                controllers=list(policies), motions=sum(len(v) for v in verified.values()),
                steps=run.count-launched)
    with (OUT/f'deployed_{part}.json').open('x') as out:
        out.write(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--part',type=int,choices=(0,1),required=True)
    main(parser.parse_args().part)
