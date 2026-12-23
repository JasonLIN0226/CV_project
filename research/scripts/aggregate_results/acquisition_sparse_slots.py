"""Post-hoc one-slot interventions at the PushT forecast query, with paired family resampling."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_baselines as B

G,C,S,A=B.G,B.C,B.S,B.A
KEYS=('pafu_write','pafu_rescore','cold4','warm4','mixed_mixed_imitate','mixed_mixed_DP')
NAMES=dict(B.H.LABEL,warm4='Supervised start, sparse 4 (CPU)',pafu_write='PaFu-KV write once',
           pafu_rescore='PaFu-KV rescore',mixed_mixed_imitate='Mixed start, full-prefix imitation')


def conditional(x, event):
    assert x.shape==event.shape==(3,96)
    totals=(x*event).reshape(3,32,3).sum((0,2))
    count=event.reshape(3,32,3).sum((0,2))
    n=count[G.WEIGHTS].sum(1)
    assert n.min()>0
    draws=totals[G.WEIGHTS].sum(1)/n
    return dict(mean=float(totals.sum()/count.sum()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
                n=int(count.sum()),families=int((count>0).sum()))


def interventions(d,model,basis,truth,trace,marks,keys):
    rows=torch.arange(96)
    q=d['q']
    ctx=A.context(d,rows,q)
    base=model[0](ctx)
    def score(indices,full=True):
        indices=indices.sort(1).values
        assert torch.all((indices[:,0]<indices[:,1])&(indices[:,1]<=q-4))
        mask=torch.ones_like(indices,dtype=torch.bool)
        mask[:,1]=full
        memory=A.slots(d,rows,q,indices,mask)
        coeff=base+model[1](ctx,memory,mask)
        return (coeff@basis['basis'].T+basis['offset']-truth).square().mean((1,2))
    values={}
    for name in keys:
        pair=torch.tensor(trace[name]['kept'])
        marked=(pair[:,:,None]==marks[:,None,:]).any(2)
        number=marked.sum(1)
        loss=score(pair)
        C.close(loss,torch.tensor(trace[name]['loss']),name)
        values[name]=dict(loss=loss.tolist(),count=number.tolist())
        if name in ('pafu_write','pafu_rescore'):
            condition=number==2
            assert torch.all(marks[:,-1]<q-4)
            safe=torch.where(condition[:,None],pair,marks[:,[0,2]])
            def swap(other,full=True):
                return .5*sum(score(torch.stack([anchor,other],1),full) for anchor in safe.T)
            latest=swap(q-4)
            single=swap(q-4,False)
            values[name].update(latest=latest.tolist(),single=single.tolist())
            for key in keys:
                if key.startswith('pafu'):
                    continue
                slots=torch.tensor(trace[key]['kept'])
                on=(slots[:,:,None]==marks[:,None,:]).any(2)
                eligible=condition&(on.sum(1)==1)
                sub=torch.where(eligible,slots[rows,(~on).long().argmax(1)],q-4)
                assert torch.all((sub[:,None]!=marks).all(1))
                values[name][key]=dict(valid=eligible.tolist(),changed=swap(sub).tolist())
    return values


def summary(results,keys):
    value=lambda k,name:np.array([r[k][name] for r in results])
    out={}
    for k in keys:
        issue=value(k,'count')
        row=dict(risk=G.paired(value(k,'loss')),none=G.paired(1.*(issue==0)),
                 one=G.paired(1.*(issue==1)),both=G.paired(1.*(issue==2)))
        if k.startswith('pafu'):
            old=value(k,'loss')
            event=issue==2
            row.update(single=conditional(value(k,'single')-old,event),
                       latest=conditional(value(k,'latest')-old,event),paired={})
            for key in keys:
                if key.startswith('pafu'):
                    continue
                valid=np.array([r[k][key]['valid'] for r in results])
                swap=np.array([r[k][key]['changed'] for r in results])
                row['paired'][key]=dict(swap=conditional(swap-old,valid),
                    swap_minus_latest=conditional(swap-value(k,'latest'),valid),
                    actual=conditional(value(key,'loss')-old,valid),
                    contribution=G.paired((value(key,'loss')-old)*valid),
                    rest=G.paired((value(key,'loss')-old)*(~valid)))
        out[k]=row
    return out


def fmt(x):
    return f"{x['mean']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]"


def render(report):
    lines=['# Why can a policy keep the marker more often and predict less accurately?','',
        'This post hoc analysis uses [the same changing distractors](changes_replay.md) and 192 extra decisions. Both slots count as marked when they show two different frames from the three-frame display. Each number averages over 96 episodes and three fitted world models.','',
        '| Policy | No marker | Exactly one | Both marked | Final MSE |','|---|---:|---:|---:|---:|']
    for k,row in report['summary'].items():
        rates=' | '.join(f"{100*row[m]['mean']:.1f}%" for m in ('none','one','both'))
        lines.append(f"| {NAMES[k]} | {rates} | {row['risk']['mean']:.5f} |")
    lines+=['','## Change one slot and repeat the forecast','',
        'Where PaFu stores two marked frames, hold one fixed and replace the other. Average both choices of which marked frame to keep. Run the same frozen world model with the same recent frames, planned actions and actual future. A replacement carries its observation, age and incoming action. Sort by time as usual. Negative changes mean lower MSE.','',
        '| PaFu control | Double-marker cases | Mask one slot, Δ [95%] | Use the most recent eligible frame, Δ [95%] |','|---|---:|---:|---:|']
    for k in ('pafu_write','pafu_rescore'):
        r=report['summary'][k]
        lines.append(f"| {NAMES[k]} | {r['single']['n']} | {fmt(r['single'])} | {fmt(r['latest'])} |")
    lines+=['','Next require that the other policy retained exactly one marker. Borrow its unmarked frame without changing the retained PaFu marker. Compare this exchange with original PaFu, then with replacing the same slot by the latest eligible frame on the same subset.','',
        '| PaFu control | Source of unmarked frame | Cases | Exchange minus PaFu [95%] | Exchange minus latest [95%] |',
        '|---|---|---:|---:|---:|']
    for k in ('pafu_write','pafu_rescore'):
        for key,x in report['summary'][k]['paired'].items():
            lines.append(f"| {NAMES[k]} | {NAMES[key]} | {x['swap']['n']} | {fmt(x['swap'])} | {fmt(x['swap_minus_latest'])} |")
    lines+=['','These are diagnostic interventions using marker labels and other policies’ stored frames. An online policy could not request a previously discarded observation. The two-column comparisons condition on different events. The latest eligible frame is the one just outside the four-frame recent window. A masked slot changes the input length seen by a world model trained with full histories.','',
        'Paired percentile intervals resample the 32 families 20,000 times with seed 65433. Conditional differences divide by the selected count in each draw. Intervals condition on three fits without a multiplicity correction. This measures sensitivity of the frozen forecast to the second slot, leaving the training mechanism and the benefit to physical control open.','']
    return '\n'.join(lines)


@torch.no_grad()
def run(stage):
    torch.set_num_threads(1)
    file=G.OUT/('baselines_paired.json' if stage=='paired' else 'baselines.json')
    original=G.read(file)
    assert original['stage']==stage and all(G.sha(G.ROOT/k)==h for k,h in original['code'].items())
    keys=KEYS+(('mixed16','cold16','mixed4') if stage=='all' else ())
    inputs=[G.read(G.OUT/f'{k}.json') for k in ('hold_replay','hold_encode','changes_replay')]
    verified=B.frozen_grid(stage)
    v='v5c'
    packet=verified[v,'cold4',17][0]
    streams,marks,val,b=B.inputs(v,packet,*inputs,{})
    rows=[]
    for j,s in enumerate(G.SEEDS):
        model=C.world(v,s,verified[v,'cold4',s][0])
        trace=original['data'][v]['raw'][j]['dynamic192']
        rows.append(interventions(streams['dynamic192'][0],model,b,val['target'],trace,marks,keys))
    result=dict(summary=summary(rows,keys),raw=rows,source=G.sha(file),script=G.sha(Path(__file__)))
    text=render(result)
    stem='slots_paired' if stage=='paired' else 'slots'
    G.save(G.OUT/(stem+'.json'),json.dumps(result,allow_nan=False))
    G.save(G.OUT/(stem+'.md'),text)
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('paired','all'),default='all')
    run(p.parse_args().stage)
