"""Compare visual interference against a time-matched stationary replay. No fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_hold as H

A,G,C,S = H.A,H.G,H.C,H.S
V = 'v5c'
NAMES = dict(H.LABEL, warm4='Supervised start, sparse 4 (CPU)')


def features(mapping, bases):
    path=C.CACHE/'changes_new_v5c.npy'
    assert G.sha(path)==mapping['new_rgb_sha256']
    x=[]
    start=0
    sources={}
    for i in range(12):
        packet=S.load(G.OUT/f'changes_encode_{i:02}.json',sources)
        assert (packet['index'],packet['parts'],packet['start'])==(i,12,start)
        assert packet['basis']==bases and packet['source']==mapping['new_rgb_sha256']
        assert packet['script']==G.sha(G.ROOT/'scripts/encode/acquisition_sparse_changes.py')
        assert packet['encoder']=='f157467ea509bc356ff9f61fd3c0d840eec5e04e'
        assert packet['absolute']<.01 and packet['relative']<1e-4
        p=C.CACHE/f'changes_p_{i:02}.npy'
        assert packet['feature']==G.sha(p)
        y=np.load(p,allow_pickle=False)
        assert y.shape==(packet['end']-start,128) and np.isfinite(y).all()
        x.append(y)
        start=packet['end']
    assert start==mapping['novel_count']
    return torch.from_numpy(np.concatenate(x)),sources


def stats(raw):
    result={}
    for method in raw[0]['64']:
        records={}
        for delay in ('64','192'):
            def values(key):
                return np.array([r[delay][method][key] for r in raw])
            error,baseline=values('loss'),values('hold')
            comp=dict(static=G.paired(baseline),dynamic=G.paired(error),change=G.paired(error-baseline))
            if method!='recent':
                h,k=values('hit'),values('hold_hit')
                comp.update(static_hit=G.paired(k),dynamic_hit=G.paired(h),hit_change=G.paired(h-k),
                            lost=G.paired(k*(1-h)),gained=G.paired(h*(1-k)))
            for ref in ('recent','diverse','mixed_mixed_CE','mixed_mixed_DP','mixed_mixed_sampled','cold_mixed_DP','cold4'):
                if method!=ref:
                    diff=error-np.asarray([r[delay][ref]['loss'] for r in raw])
                    comp['vs_'+ref]=G.paired(diff)
            records[delay]=comp
        result[method]=records
    return result


def render(result):
    def ci(m):
        x=m['ci']
        return f"{m['mean']:+.5f} [{x[0]:+.5f}, {x[1]:+.5f}]"
    lines=['# New distractors during the wait','',
           '[Analysis plan](changes_plan.md) · [Simulation checks](changes_replay.md) · [Static delay](hold_plan.md)','',
           'These are exactly the same simulated pushes and the same delays. Only the extra observations differ. The stationary condition freezes the visual distractor clock. The changing condition draws fresh distractors at every extra step. All selectors were trained on the original shorter episodes.','']
    for delay in ('192','64'):
        lines += [f'## {delay} extra decisions','','| Policy | Marker retention % static → changing | Lost / gained, % of all | Final MSE static → changing | MSE change [95%] |',
                  '|---|---:|---:|---:|---:|']
        for name,data in result['summary'].items():
            m=data[delay]
            h=' → '.join(f"{100*m[k]['mean']:.1f}" for k in ('static_hit','dynamic_hit') if k in m)
            movement=' / '.join(f"{100*m[k]['mean']:.1f}" for k in ('lost','gained') if k in m)
            risk=' → '.join(f"{m[k]['mean']:.5f}" for k in ('static','dynamic'))
            lines.append(f"| {NAMES[name]} | {h or '—'} | {movement or '—'} | {risk} | {ci(m['change'])} |")
        lines += ['','| Sparse RL on changing images, minus comparator | Continued supervision [95%] | Exact DP, same start [95%] | Visual diversity [95%] |',
                  '|---|---:|---:|---:|']
        for name in ('cold4','warm4','cold16','mixed4','mixed16'):
            if name in result['summary']:
                m=result['summary'][name][delay]
                exact='cold_mixed_DP' if name.startswith('cold') else 'mixed_mixed_DP'
                lines.append('| '+NAMES[name]+' | '+' | '.join(ci(m['vs_'+k]) for k in ('mixed_mixed_CE',exact,'diverse'))+' |')
        lines.append('')
    lines+=['Final MSE uses +6 and +12 forecasts at the last query. Lower is better. Lost and gained compare final marker hits across paired conditions. They do not measure later recovery of an evicted image within a run. Differences between RL from scratch and continued supervision also include different initial training and compute. Only the 16-path H200 arms share the original exact DP comparisons’ selector compute.','',
            'All intervals use paired resampling of 32 development families, averaging three siblings and three fitted pairs before 20,000 draws at seed 65433. They are conditional on these fits and unadjusted for multiple comparisons. The varying background adds visual interference during a stationary hold. It does not require identifying new physical dynamics or making new control decisions.','']
    return '\n'.join(lines)


@torch.no_grad()
def run(stage):
    torch.set_num_threads(1)
    arms=G.ARMS if stage=='all' else ('cold4',)
    checked=C.complete(arms)
    prior_name='hold' if stage=='all' else 'hold_cpu'
    prior=G.read(G.OUT/(prior_name+'.json'))
    assert prior['script']==G.sha(Path(H.__file__))
    packet=checked[V,'cold4',17][0]
    val,_,b=C.inputs(V,packet)
    replay=G.read(G.OUT/'changes_replay.json')
    assert not replay['errors'] and all(G.sha(G.ROOT/p)==h for p,h in replay['hashes'].items())
    mapping=replay['versions'][V]
    extra,sources=features(mapping,packet['fit']['signature']['basis'])
    ref=S.reference(V,sources)
    assert mapping['ids']==ref['ids'] and mapping['marker']==ref['markers'] and mapping['query']==ref['q']
    streams={str(delay):H.extend(val,mapping,delay,extra) for delay in (64,192)}
    warm=stage in ('paired','all')
    if warm:
        extra_runs=G.read(G.OUT/'paired_cpu.json')['data'][V]['raw']
    rows=[]
    for j,seed in enumerate(G.SEEDS):
        world=C.world(V,seed,checked[V,'cold4',seed][0])
        nets=dict(H.policies(V,seed,arms,checked))
        if warm:
            receipt=C.receipt(V,'warm4',seed)[0]
            sha=receipt['fit']['checkpoint']
            net=A.F.R.Scorer().eval().requires_grad_(False)
            net.load_state_dict(C.verified(C.CACHE/f'warm4_{V}_{seed}.pt',sha))
            assert extra_runs[j]['selector']==sha
            nets['warm4']=(net,sha,receipt['scores'])
        result={}
        for delay,data in streams.items():
            r=H.score(data,*world,b,val['target'],nets,torch.tensor(ref['markers']),int(delay))
            for name,m in r.items():
                saved=(extra_runs[j]['extended'][delay] if name=='warm4' else prior['data'][V]['raw'][j][delay][name])
                m['hold']=saved['loss']
                if name!='recent':
                    m['hold_hit']=saved['hit']
                if name in ('recent','fifo','oracle','oracle_original_age'):
                    np.testing.assert_allclose(m['hold'],m['loss'],rtol=0,atol=1e-6)
                if name in nets:
                    m['selector']=nets[name][1]
                    if name!='warm4':
                        assert prior['data'][V]['raw'][j]['0'][name]['sha256']==nets[name][1]
            result[delay]=r
        rows.append(result)
        print('completed',seed,flush=True)
    out=dict(raw=rows,summary=stats(rows),sources=sources,script=G.sha(Path(__file__)),
             hold=G.sha(G.OUT/(prior_name+'.json')),replay=G.sha(G.OUT/'changes_replay.json'))
    stem='changes' if stage=='all' else 'changes_'+stage
    text=render(out)
    G.save(G.OUT/(stem+'.json'),json.dumps(out,allow_nan=False))
    G.save(G.OUT/(stem+'.md'),text)
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('cpu','paired','all'),default='all')
    run(p.parse_args().stage)
