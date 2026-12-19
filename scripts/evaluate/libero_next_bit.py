"""Streaming single-bit control and independent late-request bounds."""
from pathlib import Path
import json

import numpy as np

from scripts.evaluate import libero_next_check as verify
from scripts.evaluate import libero_next_score as score
from scripts.evaluate import libero_next_short_score as short

OUT, sha = score.OUT, score.sha


def one_bit(readings, table):
    train, test = table[:score.N], table[score.N:]
    threshold = np.median(readings[:score.N])
    flag = (readings > threshold).astype(np.uint8)
    assert flag.nbytes==len(readings)
    by_value = []
    for side in (0,1):
        group = train[flag[:score.N]==side]
        assert len(group)>0
        by_value.append(group.mean(axis=0).argmax(-1))
    choice = np.array(by_value)[flag[score.N:]]
    unconditional = np.tile(train.mean(0).argmax(-1),(len(test),1))
    results = verify.realized(test,choice)
    return results, verify.realized(test,unconditional), dict(threshold_mm=float(threshold),
             train_counts=np.bincount(flag[:score.N]).tolist(), decisions=choice.tolist(),
             flags=flag[score.N:].tolist(), policy=np.array(by_value).tolist(),
             unconditional=unconditional[0].tolist())


def check(name, menu):
    path = OUT/f'{name}.json'
    summary = json.loads(path.read_text())
    revision = name=='short_results'
    if revision:
        rows = [ep for seed in (*score.src.FIT,*score.src.VAL) for ep in short.read(seed)[0]]
    else:
        rows = verify.all_data(name=='slide_results',summary)
    h = np.array([row['probes'][2]['trace'][-1][1] for row in rows])
    table = verify.reconstruct(rows,'success')
    primary = summary['results']['success']
    bit, base, rec = one_bit(h,table)
    current = table[score.N:]
    full = verify.realized(current,np.array(primary['act']['history']))
    physical = current.max(-1)
    actual = np.array([r['pair'][0] for r in rows[score.N:]])
    groups = np.unique(actual)
    assert len(groups)==2
    correct = np.array(rec['flags']) == (actual==groups.min())
    total = dict(decision=rec, source=sha(path), menu=menu, accuracy=verify.report(correct),
                 bit=verify.report(bit), unconditional=verify.report(base), bit_minus_default=verify.report(bit-base),
                 bit_minus_history=verify.report(bit-full), physical_minus_bit=verify.report(physical-bit))
    if primary['eligible']:
        upper = np.asarray(primary['metrics']['any_goal']['by_family']) / 100
        total['oracle_minus_bit'] = verify.report(upper-bit.reshape(16,-1).mean(1))
        total['same_fifo'] = int((np.array(primary['act']['fifo'])==np.array(primary['act']['causal'])).sum())
        total['last_two'] = sum(r[-1]==[58,59] for r in primary['paths']['None'])
    if revision:
        all_trials = [trial for r in rows[score.N:] for trial in r['trials']]
        final = np.array([trial['trace'][-2:] for trial in all_trials])
        speed = np.linalg.norm(final[:,1,2:] - final[:,0,2:],axis=1)
        won = np.array([any(trial['success']) for trial in all_trials])
        total['motion'] = dict(over_two_mm=int((speed>2).sum()), drift_success=int((won & (speed>2)).sum()),
                               successes=int(won.sum()), loss=sum(t['loss'] for t in all_trials),
                               unsupported=sum(not t['seated'] for t in all_trials))
        total['audit'] = {}
        for task in ('success','plate_only'):
            copied = []
            for row in rows:
                trials = []
                for trial in row['trials']:
                    trials.append({**trial, 'trace':[[0]*4]*3 + trial['trace'][:6]})
                copied.append({**row, 'trials':trials})
            measured = verify.evaluate(copied,summary['results'][task],task,True)
            observed = summary['checks'][task]['adaptive']
            assert abs(observed['points']-measured['adaptive']['points']) < 1.e-9
            total['audit'][task] = measured
    return total


def main():
    data = dict(source=sha(Path(__file__)), plan=sha(OUT/'bit_plan.md'))
    for key, menu in [('results','standard'),('slide_results','slide'),('short_results','short')]:
        data[menu] = check(key,menu)
        x = data[menu]
        print(menu,x['decision']['threshold_mm'], {k:v for k,v in x.items() if k not in ('decision','audit')})
    with (OUT/'bit.json').open('x') as file:
        file.write(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
