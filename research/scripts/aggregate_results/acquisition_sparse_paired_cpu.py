"""Compare the two CPU initializations with identical four-path sampling and public histories."""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_hold as H
from scripts.aggregate_results import acquisition_sparse as G
from scripts.aggregate_results import acquisition_sparse_check as C
from scripts.aggregate_results import acquisition_sparse_survival as S

ORDER = ('cold4','warm4','mixed_B0','mixed_mixed_CE')
NAMES = ('Random start','Supervised start','Supervised checkpoint','Continued supervision')
METRICS = ('mixed','terminal','hit','plus64','plus64_hit','plus192','plus192_hit')


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    checked=C.complete(('cold4',))
    warm={(v,s):C.receipt(v,'warm4',s)[0] for v in G.NAMES for s in G.SEEDS}
    hold=G.read(G.OUT/'hold_replay.json')
    enc=G.read(G.OUT/'hold_encode.json')
    assert not hold['errors'] and all(G.sha(G.ROOT/p)==h for p,h in hold['hashes'].items())
    assert G.sha(G.ROOT/'scripts/encode/acquisition_sparse_hold.py')==enc['script']
    previous=G.read(G.OUT/'hold_cpu.json')
    assert previous['script']==G.sha(Path(H.__file__))
    report=dict(script=G.sha(Path(__file__)),source=G.sha(G.OUT/'hold_cpu.json'),data={})
    for v in G.NAMES:
        native=checked[v,'cold4',17][0]
        data=C.inputs(v,native)
        val,_,basis=data
        markers=torch.tensor(S.reference(v,{})['markers'])
        extra=H.project(v,basis,enc[v])
        streams={gap:H.extend(val,hold['versions'][v],gap,extra) for gap in H.DELAY}
        raw=[]
        for j,s in enumerate(G.SEEDS):
            packet=warm[v,s]
            fit=packet['fit']
            models=C.world(v,s,packet)
            params=C.verified(C.CACHE/f'warm4_{v}_{s}.pt',fit['checkpoint'])
            check=C.replay(data,models,packet['scores'],params)
            cold=checked[v,'cold4',s][0]
            for k in ('torch','train','basis','world','actor','seed','gpu'):
                assert cold['fit']['signature'][k]==fit['signature'][k]
            for k in ('order','sampled_paths','queries_per_pass'):
                assert cold['fit']['train'][k]==fit['train'][k]
            old=G.read(G.RUNS/C.CLOCKS/v/f'crossover_{s}.json')
            assert fit['signature']['initial']==old['fit']['arms']['mixed_B0']['sha256']
            prior=previous['data'][v]['raw'][j]
            net=H.A.F.R.Scorer().eval()
            net.load_state_dict(params)
            net.requires_grad_(False)
            scores={k:old['scores'][k] for k in ORDER[2:]}
            scores.update(cold4=cold['scores'],warm4=packet['scores'])
            extended={}
            for gap,d in streams.items():
                new=H.score(d,*models,basis,val['target'],{'warm4':(net,fit['checkpoint'],packet['scores'])},markers,gap)
                if not gap:
                    assert new['warm4']['replay_differences']==0
                extended[gap]=new['warm4']
            metrics={}
            for arm in ORDER:
                m=dict(mixed=scores[arm]['mixed'],terminal=scores[arm]['terminal'])
                for gap,key in zip(H.DELAY,('','plus64','plus192')):
                    row=extended[gap] if arm=='warm4' else prior[str(gap)][arm]
                    if gap:
                        m[key]=row['loss']
                    else:
                        assert row['kept']==scores[arm]['kept']
                    m[key+'_hit' if gap else 'hit']=row['hit']
                metrics[arm]=m
            raw.append(dict(metrics=metrics,selector=fit['checkpoint'],initial=fit['signature']['initial'],
                            query_replay=check,counts=fit['train']['counts'],seconds=fit['train']['seconds'],extended=extended))
        stats={}
        for k in METRICS:
            obs={arm:np.asarray([row['metrics'][arm][k] for row in raw]) for arm in ORDER}
            delta={'vs_'+arm:obs['warm4']-obs[arm] for arm in ORDER if arm!='warm4'}
            stats[k]={arm:G.paired(x) for arm,x in {**obs,**delta}.items()}
        report['data'][v]=dict(stats=stats,raw=raw)
    text=render(report)
    G.save(G.OUT/'paired_cpu.json',json.dumps(report,allow_nan=False))
    G.save(G.OUT/'paired_cpu.md',text)
    print(text)


def render(report):
    def show(m):
        return f"{m['mean']:+.5f} [{m['ci'][0]:+.5f}, {m['ci'][1]:+.5f}]"
    lines=['# How much does initialization matter for sparse RL?','',
           '[Plan](paired_cpu_plan.md) · [Longer holds](hold_replay.md) · [Paired family scores](paired_cpu.json)','',
           'The two CPU fits use four sampled paths, matched random draws, 30 epochs and the same 1,350 updates. The supervised start inherits a dense preprocessing and training cost. All checkpoints use greedy deployment. The two archived supervision controls trained on H200.','']
    for v,d in report['data'].items():
        lines+=['## '+G.NAMES[v],'','| Policy | Native mixed MSE | Final MSE, native / +64 / +192 | Marker retained %, same order |',
                '|---|---:|---:|---:|']
        for arm,name in zip(ORDER,NAMES):
            s=d['stats']
            m=' / '.join(f"{s[k][arm]['mean']:.5f}" for k in ('terminal','plus64','plus192'))
            h=' / '.join(f"{s[k][arm]['mean']*100:.1f}" for k in ('hit','plus64_hit','plus192_hit'))
            lines.append(f"| {name} | {s['mixed'][arm]['mean']:.5f} | {m} | {h} |")
        lines+=['','| Supervised-start RL minus | Mixed MSE [95%] | Final MSE at +192 [95%] |','|---|---:|---:|']
        for arm,name in zip(ORDER,NAMES):
            if arm!='warm4':
                lines.append(f"| {name} | {show(s['mixed']['vs_'+arm])} | {show(s['plus192']['vs_'+arm])} |")
        count=np.mean([r['counts']['reader_calls'] for r in d['raw']])
        lines+=['',f"Supervised-start sparse continuation evaluated {count:,.0f} memory forecasts on average, or {count/60455316:.1%} of one table. The starting selector itself required the table.",'']
    lines+=['Mixed risk gives half the weight to the final forecast and half to the mean of earlier ones. Each forecast averages +6 and +12 feature MSE. Negative error changes favor the supervised-start RL policy. Paired percentile intervals use 20,000 bootstrap draws of 32 development families with siblings and all three fits kept together. Intervals condition on these fits. No multiplicity correction or confirmation data.','']
    return '\n'.join(lines)


if __name__=='__main__':
    run()
