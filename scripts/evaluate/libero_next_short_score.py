"""Audit action coverage and recompute all qualifying comparisons after the menu revision."""
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import libero_next_check as check
from scripts.evaluate import libero_next_score as base
from scripts.evaluate import libero_next_short as revision

OUT, sha, src = revision.OUT, revision.sha, revision.src


def read(seed):
    parent, _, _, digest = base.load(seed, True)
    name = f'seed_{seed}.json'
    packet = json.loads((OUT/'short'/name).read_text())
    assert packet['parent'] == sha(OUT/'families'/name) and packet['slide'] == digest
    assert packet['source'] == sha(Path(revision.__file__))
    assert packet['protocol'] == sha(OUT/'short_protocol.md')
    assert packet['seed'] == seed and packet['steps'] == 364
    for episode, fresh in zip(parent,packet['rows']):
        assert episode['pair'] == fresh['pair'] and fresh['repeated']==0
        table = []
        for profile, new in enumerate(fresh['trials']):
            chunk = episode['trials'][profile*4:profile*4+3]
            assert not new['unsafe']
            assert len(new['trace']) == revision.NEW[profile][2]+9
            for entry in chunk:
                for key in ('drive','trace'):
                    assert entry[key][:6] == new[key][:6]
            table.extend([new,*chunk])
        episode['trials'] = table
        assert len(table)==16
    return parent, packet['seconds'], sha(OUT/'short'/name)


def differences(table):
    a = table[base.N:].reshape(16,4,3,16)
    cover = a.max(-1)
    return dict(reachable=cover.mean(0).tolist(),
                by_goal=cover.mean((0,1)).tolist(),
                physical=check.report(cover), common=check.report(a.mean(1).max(-1)))


def audit(rows, result, table, now, prefix):
    y, observed = table[:base.N], table[base.N:]
    for name, record in result['act'].items():
        actual = check.realized(observed,np.array(record))
        calc = check.report(actual)
        for k, value in calc.items():
            assert abs(value-result['metrics'][name][k]) < 1e-9
    _, online, ideal, peak = check.stronger(y,observed,now,prefix)
    report = differences(table)
    for name in ('common','physical'):
        assert abs(result['metrics'][name]['points']-report[name]['points'])<1e-8
    for key, trail in result['paths'].items():
        z = np.array(trail)
        assert z.shape == (base.M,59,2) and (z[:,0]==[0,1]).all()
        for i in range(1,59):
            u, v = z[:,i-1], z[:,i]
            assert ((v == i+1) | (v[:,:,None] == u[:,None,:]).any(2)).all()
    report.update(adaptive=check.report(online), ideal_after_adaptive=check.report(ideal),
                  common_profile=check.report(peak))
    return report


def main():
    start = time.monotonic()
    seeds = [*src.FIT,*src.VAL]
    records = [read(s) for s in seeds]
    rows = [r for packet,_,_ in records for r in packet]
    recent, history, _ = base.inputs(rows)
    prefix = np.array([[r['trials'][i]['trace'][2:6] for i in range(0,16,4)] for r in rows])
    assert prefix.shape == (112,4,4,4)
    now = check.distances(recent)
    obs = base.old.distances(history,base.N)
    pca, info = base.old.stream_pca(history,base.N,4)
    trend = check.distances(base.summarize(history))
    result = dict(source=sha(Path(__file__)), parent=sha(OUT/'slide_results.json'),
                  scorer=sha(Path(base.__file__)), protocol=sha(OUT/'short_protocol.md'),
                  costs=sum(a[1] for a in records), steps=len(records)*364,
                  receipts={s:r[2] for s,r in zip(seeds,records)}, projection=info, results={}, checks={})
    for task in ('success','plate_only'):
        y = check.reconstruct(rows,task)
        assert np.array_equal(y,np.array([[t[task] for t in ep['trials']] for ep in rows]).transpose(0,2,1))
        rec = base.analyze(y,now,obs,prefix,pca,trend)
        result['checks'][task] = audit(rows,rec,y,now,prefix)
        result['results'][task] = rec
        print(task, rec['strongest'],rec['recovered'],result['checks'][task])
        print({k:round(v['points'],3) for k,v in rec['metrics'].items()})
    result['score_s'] = time.monotonic()-start
    with (OUT/'short_results.json').open('x') as file:
        file.write(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
