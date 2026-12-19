"""F1 and bounded memory tests for three independently crossed physical effects."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetchpush_pose as Q
from scripts.aggregate_results import physical_fetchpush_precision as R
from scripts.evaluate import physical_fetchpush_insert as I

P,C,K,OUT,L = Q.P,Q.C,Q.K,Q.OUT,Q.L
CASES = [(50,10),(50,5),(25,10),(25,5)]


def bank(split):
    original = Q.read(split)
    changed = P.WORK/f'insert_{split}.npz'
    rec = json.loads((OUT/f'insert_{split}.json').read_text())
    keys = ('sha256','anchor','source','generator','protocol')
    assert [rec[k] for k in keys] == [L.sha(f) for f in
        (changed,P.WORK/f'{split}.npz',I.__file__,P.__file__,OUT/'insert.md')]
    common = ('seed','history','state','mass','mu','sequence')
    result = {}
    with np.load(changed) as alt:
        for k in common:
            np.testing.assert_array_equal(original[k],alt[k])
            result[k] = original[k]
        for k in ('yaw','tilt','distance','distances','yaw_error','violation','delta','pose'):
            v = original[k]
            assert v.shape[1]==9
            added = alt[k].reshape(len(v),9,2,*v.shape[2:])
            result[k] = np.concatenate((v[:,:,None],added),axis=2).reshape(len(v),27,*v.shape[2:])
    np.testing.assert_array_equal(R.relabel(result,50,10)['pose'],result['pose'])
    return result


def factors(y):
    n = len(y)
    group = y.reshape(n,3,3,3,16,5)
    metrics = dict(recent=y.mean(1).max(1).mean(1),ceiling=y.max(2).mean((1,2)))
    for key,axis in [('joint',None),('friction',1),('mass',2),('insert',3)]:
        z = y[:,None] if axis is None else np.moveaxis(group,axis,3).reshape(n,9,3,16,5)
        best = z.max(3)
        gap = best.mean(2)-z.mean(2).max(2)
        common = (z==best[:,:,:,None,:]).all(2).any(2)
        np.testing.assert_array_equal(gap>1e-9, ~common)
        metrics[key+'_gain'] = gap.mean((1,2))
        metrics[key+'_no_shared'] = (~common).mean((1,2))
    np.testing.assert_allclose(metrics['joint_gain'],metrics['ceiling']-metrics['recent'],atol=1e-12)
    stats = C.summarize(metrics)
    stats['best_common'] = stats.pop('recent')
    return stats


def expand(b):
    out = {}
    for k,v in b.items():
        if not isinstance(v,np.ndarray):
            continue
        if k in ('history','sequence','seed'):
            out[k] = v.repeat(3,axis=0)
        elif v.shape[1]==27:
            out[k] = v.reshape(3*len(v),9,*v.shape[2:])
    return out


def evaluate(a,b,d,r,sensor,gru):
    def relabel(bank):
        h = expand(R.relabel(bank,d,r))
        if sensor=='coarse':
            h['distance'] = np.where(h['distance']<d*.001,0.,.10)
        return h
    at,bt = relabel(a),relabel(b)
    rec = Q.evaluate(at,bt,'pose',sensor,gru)
    y = bt['pose'].reshape(-1,16,5)
    raw = {k:np.array(v['families']).reshape(len(b['seed']),3).mean(1) for k,v in rec['scores'].items()}
    for k,v in rec['logs'].items():
        s = Q.scoring(y,np.array(v['actions'])).reshape(len(b['seed']),27)
        np.testing.assert_allclose(raw[k],s.mean(1),atol=1e-12)
    rec['scores'] = C.summarize(raw)
    K.intervals(rec['scores'], raw)
    rec['independent_families'] = len(b['seed'])
    return rec


def run(mode):
    b = bank('dev')
    paths = [Path(__file__),Path(Q.__file__),Path(R.__file__),Path(I.__file__),OUT/'insert.md',
             OUT/'insert_dev.json',OUT/'controls.md',OUT/'scores.json']
    result = {}
    if mode != 'physics':
        a = bank('train')
        assert not np.intersect1d(a['seed'],b['seed']).size
        paths += [OUT/'insert_train.json', OUT/'insert_physics_scores.json']
        earlier = json.loads((OUT/'insert_physics_scores.json').read_text())['results']
    for i,(d,r) in enumerate(CASES):
        key = f'{d}_{r}'
        if mode=='physics':
            row = result[key] = factors(R.relabel(b,d,r)['pose'])
            print(key,{k:round(v['mean']*100,2) for k,v in row.items()},flush=True)
        elif earlier[key]['joint_gain']['mean']>=.15:
            rec = result[key] = evaluate(a,b,d,r,mode,i==0)
            print(key,mode,rec['best'],{k:round(v['mean']*100,2) for k,v in rec['scores'].items()
                  if k in ('recent','prior','full','project','lead','upper_lead','exact_measurement',
                           'advance','privileged','packed75','goal_cover','gru',rec['best'])},flush=True)
    return dict(results=result,hashes={str(p.relative_to(L.ROOT)):L.sha(p) for p in paths})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['physics','yaw','coarse'])
    mode = parser.parse_args().mode
    analysis = run(mode)
    with (OUT/('insert_'+mode+'_scores.json')).open('x') as f:
        json.dump(analysis,f,allow_nan=False)
