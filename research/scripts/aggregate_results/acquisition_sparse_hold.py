"""Evaluate unmodified policies after longer neutral holds, on matched public PushT development pushes."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse as G
from scripts.aggregate_results import acquisition_sparse_check as C
from scripts.aggregate_results import acquisition_sparse_survival as S

A, CACHE = C.A, C.CACHE
DELAY = (0, 64, 192)
CONTROLS = ('recent','fifo','diverse','oracle','oracle_original_age')
LABEL = dict(recent='Recent only',fifo='FIFO',diverse='Visual diversity',oracle='Known marker pair',
             oracle_original_age='Same pair, original age',cold4='Random start, sparse 4 (CPU)',
             mixed_B0='Supervised start',mixed_mixed_CE='Continued supervision',
             mixed_mixed_DP='Supervised start, exact DP',cold_DP='Random start, terminal DP',cold_mixed_DP='Random start, mixed DP',
             mixed_mixed_sampled='Supervised start, table 16',cold_mixed_sampled='Random start, table 16',
             mixed16='Supervised start, sparse 16',cold16='Random start, sparse 16',mixed4='Supervised start, sparse 4')
OLD = {
    'mixed_B0':('acquisition_crossover_20261212','crossover'),
    'mixed_mixed_CE':('acquisition_crossover_20261212','crossover'),
    'mixed_mixed_DP':('acquisition_crossover_20261212','crossover'),
    'cold_mixed_DP':('acquisition_learned_20261213','targets'),
    'cold_DP':('acquisition_crossover_20261212','crossover'),
    'mixed_mixed_sampled':('acquisition_mixed_start_20261213','sampled'),
    'cold_mixed_sampled':('acquisition_sampled_20261213','sampled')
}


def project(v, b, info):
    image = CACHE/f'hold_new_{v}.npy'
    file = CACHE/f'hold_z_{v}.npy'
    assert G.sha(image)==info['input_sha256'] and G.sha(file)==info['output_sha256']
    assert info['relative']<=1e-4 and info['absolute']<=.01
    z = torch.from_numpy(np.load(file,allow_pickle=False))
    assert z.shape==(info['images'],5120) and torch.isfinite(z).all()
    return ((z-b['mean'])/b['std']-b['center']) @ b['proj']


def extend(native, mapping, delta, extra):
    q0=native['q']
    d = {k:native[k] for k in ('q','p','actions')}
    if not delta:
        return d
    changed=mapping['delays'][str(delta)]
    assert changed['valid'] and changed['query']==(q0+delta).tolist()
    tmax=int(q0.max())+delta
    p=native['p'].new_zeros(96,tmax+1,128)
    act=native['actions'].new_zeros(96,tmax+12,2)
    for i,clock in enumerate(q0.tolist()):
        q=clock+delta
        f=torch.tensor(changed['frame_map'][i])
        u=torch.tensor(changed['action_map'][i])[:q+12]
        assert torch.equal(f[q-3:q+13],torch.arange(clock-3,clock+13))
        assert torch.equal(u[q-4:q+12],torch.arange(clock-4,clock+12))
        assert torch.equal(f[:mapping['insert_after']+1],torch.arange(mapping['insert_after']+1))
        f=f[:q+1]
        assert f.max()<=clock and f.min()>=-len(extra) and u.min()>=0 and u.max()<clock+12
        p[i,:q+1]=torch.cat((d['p'][i],extra.flip(0)))[f]
        act[i,:q+12]=d['actions'][i,u]
    result=dict(q=q0+delta,p=p,actions=act)
    rows=torch.arange(96)
    assert torch.equal(A.context(d,rows,q0),A.context(result,rows,result['q']))
    return result


def policies(v,s,arms,checked):
    for name in (*OLD,*arms):
        path=CACHE/'weights'/v/str(s)/(name+'.pt')
        if name in OLD:
            folder,stem=OLD[name]
            info=G.read(G.RUNS/folder/v/f'{stem}_{s}.json')
            tag=info['fit']['arms'][name]['sha256']
            expected=info['scores'][name]
        else:
            info=checked[v,name,s][0]
            tag=info['fit']['checkpoint']
            expected=info['scores']
            if name=='cold4':
                path=CACHE/f'cold4_{v}_{s}.pt'
        net=A.F.R.Scorer()
        net.load_state_dict(C.verified(path,tag))
        yield name,(net.eval().requires_grad_(False),tag,expected)


def score(d, base, adapter, b, truth, models, marks, delta):
    rows=torch.arange(96)
    q=d['q']
    ctx=A.context(d,rows,q)
    pred=base(ctx)
    out={}
    for name in (*CONTROLS,*models):
        coeff=pred
        idx=None
        if name!='recent':
            if name=='fifo':
                idx=A.slot_indices(q,'fifo')[0]
            elif name.startswith('oracle'):
                idx=marks[:,[0,2]]
            else:
                idx=A.streaming(d,rows,None if name=='diverse' else models[name][0])
            assert torch.all((idx[:,0]>=0)&(idx[:,0]<idx[:,1])&(idx[:,1]<=q-4))
            mask=torch.ones_like(idx,dtype=torch.bool)
            mem=A.slots(d,rows,q,idx,mask)
            if name=='oracle_original_age':
                mem[..., -1]=(q[:,None]-delta-idx)/64.
            coeff=pred+adapter(ctx,mem,mask)
        recon=coeff @ b['basis'].T + b['offset']
        mse=(recon-truth).square().mean(-1)
        assert mse.shape==(96,2) and torch.isfinite(mse).all()
        row=dict(loss=mse.mean(1).tolist(),horizon=mse.tolist())
        if idx is not None:
            row.update(hit=(idx[:,:,None]==marks[:,None,:]).any(2).any(1).int().tolist(),kept=idx.tolist())
        if name in models and not delta:
            ref=models[name][2]
            same=(torch.tensor(ref['kept'])==idx).all(1)
            row.update(replay_differences=int((~same).sum()),sha256=models[name][1])
            if name=='cold4':
                assert same.all()
            assert same.any()
            C.close(mse.mean(1)[same],torch.tensor(ref['terminal'])[same],name)
        out[name]=row
    if not delta:
        assert out['oracle']['loss']==out['oracle_original_age']['loss']
    return out


def summary(raw):
    metrics={}
    for name in raw[0][0]:
        risk=np.array([[row[gap][name]['loss'] for row in raw] for gap in DELAY])
        metric=dict(mse=[G.paired(x) for x in risk],long_minus_native=G.paired(risk[-1]-risk[0]))
        if name!='recent':
            hit=np.array([[row[gap][name]['hit'] for row in raw] for gap in DELAY])
            metric.update(hit=[G.paired(x) for x in hit],hit_change=G.paired(hit[-1]-hit[0]))
        metrics[name]=metric
        if name in ('recent','fifo','oracle_original_age'):
            np.testing.assert_allclose(risk[0],risk[1],atol=1e-6)
            np.testing.assert_allclose(risk[0],risk[2],atol=1e-6)
    for name,ref in [('mixed16','mixed_mixed_DP'),('mixed16','mixed_mixed_CE'),('cold16','cold_mixed_DP'),
                     ('mixed16','mixed_mixed_sampled'),('cold4','cold_mixed_DP'),('oracle','recent')]:
        if name in metrics and ref in metrics:
            delta=np.array([[np.subtract(row[gap][name]['loss'],row[gap][ref]['loss']) for row in raw] for gap in DELAY])
            metrics[name].setdefault('vs',{})[ref]=[G.paired(x) for x in delta]
    return metrics


def render(report):
    def fmt(x):
        return f"{x['mean']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]"
    lines=['# Longer physical delays on the same PushT pushes','',
           '[Plan](hold_plan.md) · [Simulator replay](hold_replay.md) · [New image checks](hold_encode.json)','',
           'Frozen policies trained with 45–51 decisions were deployed for 45–51, 109–115 and 237–243 decisions. The extra commands hold the pusher still before its final approach. The distractors pause with the hold. The recent images, planned controls and observed futures at the last query agree exactly. No selector is retrained.','',
           'Final MSE averages the +6 and +12 full feature errors, lower is better. A hit means at least one of the three transient marked frames is present. The privileged pair contains both endpoint frames of the display. Resetting their ages in the final forecast changes only two scalar world model inputs.','']
    for v,version in report['data'].items():
        lines += ['## '+G.NAMES[v],'','| Policy | Native | +64 | +192 | +192 minus native [95%] | Hit % native / +64 / +192 |',
                  '|---|---:|---:|---:|---:|---:|']
        for name,metric in version['summary'].items():
            loss=' | '.join(f"{x['mean']:.5f}" for x in metric['mse'])
            hits=' / '.join(f"{100*x['mean']:.1f}" for x in metric.get('hit',[])) or '—'
            lines.append(f"| {LABEL[name]} | {loss} | {fmt(metric['long_minus_native'])} | {hits} |")
        lines+=['','| Paired forecast contrast | Native [95%] | +64 [95%] | +192 [95%] |','|---|---:|---:|---:|']
        for name,metric in version['summary'].items():
            for ref,data in metric.get('vs',{}).items():
                lines.append('| '+LABEL[name]+' − '+LABEL[ref]+' | '+' | '.join(map(fmt,data))+' |')
        lines += ['',f"CPU inference disagreed with the original final subset on {version['delta']} of {version['count']} policy-episode replays at native length. All delay contrasts use the same CPU inference implementation. The original training hardware is listed in the fit report.",'']
    lines+=['Each row averages three seeds and 96 development episodes. Intervals resample 32 paired families 20,000 times after averaging siblings and fitted seeds. They condition on these fits with no multiplicity adjustment. Four-path CPU comparisons also change sampling budget and training hardware. The stationary interval is a test of age and repeated retention decisions. Generalization to new tasks, changing distractors throughout the gap, and physical decision success remain open.','']
    return '\n'.join(lines)


@torch.no_grad()
def run(cpu):
    torch.set_num_threads(1)
    arms=('cold4',) if cpu else G.ARMS
    checked=C.complete(arms)
    provenance={}
    hold=S.load(G.OUT/'hold_replay.json',provenance)
    enc=S.load(G.OUT/'hold_encode.json',provenance)
    assert hold['errors']==0 and all(G.sha(G.ROOT/p)==sha for p,sha in hold['hashes'].items())
    assert enc['script']==G.sha(G.ROOT/'scripts/encode/acquisition_sparse_hold.py')
    assert enc['revision']=='f157467ea509bc356ff9f61fd3c0d840eec5e04e'
    result=dict(arms=arms,script=G.sha(Path(__file__)),sources=provenance,data={})
    for v in G.NAMES:
        ref=S.reference(v,provenance)
        mapping=hold['versions'][v]
        assert ref['ids']==mapping['ids'] and ref['q']==mapping['query'] and ref['markers']==mapping['marker']
        assert mapping['new_rgb_sha256']==enc[v]['input_sha256']
        packet=checked[v,'cold4',17][0]
        assert packet['development']['input_sha256']==mapping['validation_sha256']
        val,_,basis=C.inputs(v,packet)
        extra=project(v,basis,enc[v])
        streams={gap:extend(val,mapping,gap,extra) for gap in DELAY}
        raw=[]
        delta=count=0
        for seed in G.SEEDS:
            print('Replaying',v,seed,arms,flush=True)
            pkt=checked[v,'cold4',seed][0]
            base,adapter=C.world(v,seed,pkt)
            nets=dict(policies(v,seed,arms,checked))
            rows={gap:score(stream,base,adapter,basis,val['target'],nets,torch.tensor(ref['markers']),gap)
                  for gap,stream in streams.items()}
            delta+=sum(rows[0][name]['replay_differences'] for name in nets)
            count+=len(nets)*96
            raw.append(rows)
        result['data'][v]=dict(summary=summary(raw),raw=raw,delta=delta,count=count)
    stem='hold_cpu' if cpu else 'hold'
    text=render(result)
    G.save(G.OUT/(stem+'.json'),json.dumps(result,allow_nan=False))
    G.save(G.OUT/(stem+'.md'),text)
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',action='store_true',help='Earlier CPU arm with the archived controls')
    run(p.parse_args().cpu)
