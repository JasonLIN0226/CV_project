"""A matched sparse feedback ablation with all targets kept out of the selector."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_changes as D

H,A,G,C,S=D.H,D.A,D.G,D.C,D.S


def packet(v, seed, original):
    x=G.read(G.OUT/v/f'final4_{seed}.json')
    assert x['development']==original['development'] and x['families']==original['families']
    assert x['fit']==G.read(C.CACHE/f'final4_{v}_{seed}.json')
    fit=x['fit']
    sig=fit['signature']
    assert sig['arm']=='final4' and sig['objective']=='terminal'
    assert all(G.sha(G.ROOT/f)==h for f,h in sig['source'].items())
    for k,val in original['fit']['signature'].items():
        if k not in ('arm','source'):
            assert sig[k]==val
    info=fit['train']
    assert info['sampled_paths']==4 and len(info['curve'])==len(info['cumulative'])==30
    assert np.isfinite(info['curve']).all() and info['counts']==info['cumulative'][-1]
    assert info['order']==original['fit']['train']['order']
    for a,b in zip(info['cumulative'],original['fit']['train']['cumulative']):
        for k in ('active_decisions','sampled_queries','selector_calls','updates','paths','base_calls'):
            assert a[k]==b[k]
        assert a['base_calls']<=a['reader_calls']<=a['sampled_queries']
    G.trace(x['scores'],np.asarray(original['scores']['q']))
    return x


def summary(rows):
    out={}
    for name in rows[0]['final4']:
        a,b=(np.array([r[k][name] for r in rows]) for k in ('final4','cold4'))
        out[name]=dict(final=G.paired(a),mixed=G.paired(b),delta=G.paired(a-b))
    return out


def render(report):
    lines=['# Does sparse RL need intermediate feedback?','',
           '[Plan](terminal_plan.md) · [Initial exposure](exposure.md) · [Static delay](hold_replay.md)','',
           'Both policies start at identical random weights and use four sampled paths per history on CPU. Every query is evaluated. Only the weights on forecast errors change. Both propagate later feedback to all preceding decisions. The terminal policy uses the last forecast exclusively. Mixed feedback splits weight equally between the last forecast and the mean of all previous forecasts.','',
           'Deltas are terminal-only training minus mixed training. A positive error difference favors mixed. A negative retention difference favors mixed. Marker hits are percentages and retention differences are in percentage points.','']
    for v,section in report['data'].items():
        lines+=['## '+G.NAMES[v],'','| Metric | Terminal training | Mixed training | Paired difference [95%] |','|---|---:|---:|---:|']
        for label,z in section['stats'].items():
            scale=100. if 'retained' in label else 1.
            def value(x):
                return f"{x*scale:.2f}" if scale>1 else f"{x:.5f}"
            delta=z['delta']
            lines.append(f"| {label} | {value(z['final']['mean'])} | {value(z['mixed']['mean'])} | "
                         f"{value(delta['mean'])} [{value(delta['ci'][0])}, {value(delta['ci'][1])}] |")
        a,b=[np.mean([x['work'][k] for x in section['runs']]) for k in ('final4','cold4')]
        lines+=['',f"Training evaluated {a:,.0f} and {b:,.0f} memory forecasts on average, respectively, after within-batch sharing. Both sampled the same number of decisions and used the same schedule of 1,350 updates.",'']
    lines+=['Forecast losses average standardized image-feature MSE at +6 and +12. Longer conditions report the final forecast only. Intervals use 20,000 paired draws of 32 families, keeping siblings and all three fits together. These are exploratory, conditional on the fitted seeds and unadjusted for multiple comparisons. An effect of weighting does not identify which intermediate gradients were responsible.','']
    return '\n'.join(lines)


@torch.no_grad()
def run(native):
    torch.set_num_threads(1)
    cold=C.complete(('cold4',))
    estimates={(v,s):packet(v,s,cold[v,'cold4',s][0]) for v in G.NAMES for s in G.SEEDS}
    report=dict(script=G.sha(Path(__file__)),data={})
    if not native:
        saved=G.read(G.OUT/'hold_cpu.json')
        assert saved['script']==G.sha(Path(H.__file__))
        hold=G.read(G.OUT/'hold_replay.json')
        change=G.read(G.OUT/'changes_replay.json')
        fixed=G.read(G.OUT/'hold_encode.json')
        report['inputs']={f:G.sha(G.OUT/f) for f in ('hold_cpu.json','hold_replay.json','hold_encode.json','changes_replay.json')}
    for v in G.NAMES:
        ref=S.reference(v,{})
        marks=torch.tensor(ref['markers'])
        data=C.inputs(v,cold[v,'cold4',17][0])
        val,_,basis=data
        streams={}
        if not native:
            streams['static']=H.extend(val,hold['versions'][v],192,H.project(v,basis,fixed[v]))
            if v=='v5c':
                m=change['versions'][v]
                features,hashes=D.features(m,cold[v,'cold4',17][0]['fit']['signature']['basis'])
                report['encodings']=hashes
                streams['changing']=H.extend(val,m,192,features)
        runs=[]
        for j,s in enumerate(G.SEEDS):
            pred=C.world(v,s,estimates[v,s])
            packages={'final4':estimates[v,s],'cold4':cold[v,'cold4',s][0]}
            row=dict(work={},snapshots={},check={})
            models={}
            for key,x in packages.items():
                h=x['fit']['checkpoint']
                weights=C.verified(C.CACHE/f'{key}_{v}_{s}.pt',h)
                score=x['scores']
                row['check'][key]=C.replay(data,pred,score,weights)
                net=A.F.R.Scorer().eval().requires_grad_(False)
                net.load_state_dict(weights)
                models[key]=(net,h,score)
                hit=(torch.tensor(score['kept'])[:,:,None]==marks[:,None,:]).any(2).any(1)
                row[key]={'Native final MSE':score['terminal'],'Native earlier MSE':score['early'],
                          'Native mixed MSE':score['mixed'],'Native marker retained':hit.int().tolist()}
                row['work'][key]=x['fit']['train']['counts']['reader_calls']
                row['snapshots'][key]=h
            for cond,d in streams.items():
                z=H.score(d,*pred,basis,val['target'],models,marks,192)
                for key in models:
                    row[key]['+192 '+cond+' final MSE']=z[key]['loss']
                    row[key]['+192 '+cond+' marker retained']=z[key]['hit']
                if cond=='static':
                    assert z['cold4']['kept']==saved['data'][v]['raw'][j]['192']['cold4']['kept']
            runs.append(row)
        report['data'][v]=dict(runs=runs,stats=summary(runs))
    text=render(report)
    stem='terminal_native' if native else 'terminal'
    G.save(G.OUT/(stem+'.md'),text)
    G.save(G.OUT/(stem+'.json'),json.dumps(report,allow_nan=False))
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--native',action='store_true')
    run(p.parse_args().native)
