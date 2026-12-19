"""Paired development evaluation for the independent LeWM write-rate intervention."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.train_scorer import lewm_rate as rate
from scripts.evaluate.independent_lewm_native import interval,decomposition

le = rate.le


def diverse(x, order):
    rows = torch.arange(len(x))
    kept = order[:,:2]
    assert (kept>=0).all()
    ids = torch.tensor([[0,1],[0,2],[1,2]])
    for v in order[:,2:].T:
        pool = torch.column_stack((kept,v))
        tokens = le.dp.gather(x,rows,pool.clamp_min(0))
        d = (tokens[:,ids[:,0]]-tokens[:,ids[:,1]]).square().sum(2)
        chosen = ids[d.argmax(-1)]
        kept = torch.where((v>=0)[:,None],pool.gather(1,chosen),kept)
    return kept


def swaps(t,ids):
    rows = torch.arange(len(t))
    age = torch.where(ids>=0,t[:,None]-ids,0)
    valid = (rows[:,None]//3!=rows[None,:]//3)&(t[None]>=age.max(1).values[:,None])
    available = valid.any(1)
    choice = torch.rand(valid.shape,generator=torch.Generator().manual_seed(605))
    donors = choice.masked_fill(~valid,-1).argmax(1)
    times = (t[donors,None]-age).masked_fill(ids<0,-1)
    times[~available] = -1
    assert (donors[available]//3!=rows[available]//3).all()
    assert torch.equal((times>=0)[available],(ids>=0)[available])
    return donors,times,available


def adapters(mode,seed):
    archive,old,folder,out = rate.locations()
    if mode=='archived':
        saved = torch.load(archive/f'weights_{seed}.pt',map_location='cpu',weights_only=True)
        receipt = json.loads((old/f'native_fit_{seed}.json').read_text())['adapters']
        params = dict(empty=saved['empty'],native=saved['shared'],rate=saved['shared'])
        hashes = dict(empty=receipt['empty'],native=receipt['adapter'],rate=receipt['adapter'])
    else:
        path = folder/f'fit_{seed}.pt'
        rec = json.loads((out/f'fit_{seed}.json').read_text())
        assert rec['trained']==rate.sha(path) and rec['source']==rate.sha(Path(rate.__file__))
        assert rec['protocol']==rate.sha(out/'protocol.md') and rec['seed']==seed
        assert rec['normalization']==rate.sha(archive/'observation_scale.pt')
        params = torch.load(path,map_location='cpu',weights_only=True)
        hashes = rec['final']
    models = {}
    for key in ('empty','native','rate'):
        net = le.Adapter()
        net.load_state_dict(params[key])
        assert le.dp.digest(net)==hashes[key]
        models[key] = le.dp.freeze(net)
    return models,hashes


def random_loss(x, order, t, model, ctx, pred, target):
    i,j = torch.triu_indices(order.shape[1],order.shape[1],1)
    rows, pairs = torch.where(order[:,j]>=0)
    losses = torch.zeros(len(order),dtype=torch.float64)
    for r,idx in zip(rows.split(1024),pairs.split(1024)):
        ids = torch.stack((order[r,i[idx]],order[r,j[idx]]),-1)
        y = pred[r]+model(ctx[r],rate.memory(x,r,t[r],ids))
        losses.index_add_(0,r,(y-target[r]).double().square().mean(1))
    count = (order>=0).sum(1)
    expected = count*(count-1)//2
    assert torch.equal(rows.bincount(),expected)
    return (losses/expected).numpy(),len(rows)


def eval_clock(batch,nets,slot):
    base,x,q,tables = batch
    t = q+5*(slot-1)
    rows = torch.arange(len(q))
    _,ctx,pred,target = le.read(base,rows,slot)
    mask = torch.full((len(q),2),-1)
    errors = {'A0':pred-target,'empty':pred+nets['empty'](ctx,rate.memory(x,rows,t,mask))-target}
    counts = {'empty':len(q)}
    randoms = {}
    stored = {}
    for key in ('native','rate'):
        model = nets[key]
        order = tables[key][t]
        order = order[:,:(order>=0).sum(1).max()]
        n = (order>=0).sum(1)[:,None]
        slots = {'full':order,'mask':mask,'fifo':order.gather(1,n-torch.tensor([2,1])),
                 'endpoints':torch.stack((order[:,0],order.gather(1,n-1)[:,0]),1),
                 'diverse':diverse(x,order)}
        stored[key+'_order'] = order.numpy()
        stored[key+'_diverse'] = slots['diverse'].numpy()
        for name,ids in slots.items():
            policy = key+'_'+name
            errors[policy] = pred+model(ctx,rate.memory(x,rows,t,ids))-target
            counts[policy] = len(q)
            if name in ('full','diverse'):
                donor, foreign, ok = swaps(t,ids)
                assert ((foreign[:,:,None]==order[donor,None,:]).any(-1)|(foreign<0)).all()
                info = rate.memory(x,donor,t[donor],foreign)
                mismatch = pred+model(ctx,info)-target
                errors[policy+'_swap'] = mismatch.masked_fill(~ok[:,None],torch.nan)
                counts[policy+'_swap'] = len(q)
                stored[policy+'_donor'] = donor.masked_fill(~ok,-1).numpy()
        randoms[key+'_uniform'],counts[key+'_uniform'] = random_loss(x,order,t,model,ctx,pred,target)
    scores = {k:e.double().square().mean(1).numpy() for k,e in errors.items()}
    pieces = {k:decomposition(e) for k,e in errors.items() if torch.isfinite(e).all()}
    for k,e in errors.items():
        if k not in pieces:
            g = e.double().reshape(32,3,-1)
            center = g.mean(1,keepdim=True)
            pieces[k] = torch.stack((center.square().mean((1,2)),(g-center).square().mean((1,2))),1).numpy()
    return scores|randoms,pieces,counts,stored


def metrics(values,pieces,visible):
    scores = {k:v.mean(0).reshape(32,3).mean(1) for k,v in values.items()}
    comps = {k:v.mean(0) for k,v in pieces.items()}
    results = {k:interval(v) for k,v in scores.items()}
    effects = {}
    for a in ('native_full','rate_full','rate_diverse','rate_endpoints','rate_fifo','rate_uniform'):
        for b in scores:
            if a!=b:
                effects[a+'_minus_'+b] = interval(scores[a]-scores[b])
        effects[a+'_minus_1.05A0'] = interval(scores[a]-1.05*scores['A0'])
    pieces_out = {}
    for k,v in comps.items():
        np.testing.assert_allclose(v.sum(-1),scores[k],rtol=1e-10,atol=1e-12,equal_nan=True)
        pieces_out[k] = dict(mean=interval(v[:,0]),centered=interval(v[:,1]),
                             vs_empty_mean=interval((v-comps['empty'])[:,0]),
                             vs_empty_centered=interval((v-comps['empty'])[:,1]),
                             vs_native_full_centered=interval((v-comps['native_full'])[:,1]))
    strata = {}
    for key,idx in [('distinguishable',visible),('identical',~visible)]:
        strata[key] = {k:interval(v[idx]) for k,v in scores.items()}
        for a,b in [('rate_full','empty'),('rate_full','native_full'),('rate_full','rate_mask')]:
            strata[key][a+'_minus_'+b] = interval((scores[a]-scores[b])[idx])
            strata[key][a+'_minus_'+b+'_centered'] = interval((comps[a]-comps[b])[idx,1])
    return dict(scores=results,effects=effects,components=pieces_out,strata=strata,
                missing={k:int((~np.isfinite(v[0])).sum()) for k,v in values.items() if k.endswith('swap')})


def exposed(batch,old):
    base,x,q,tables = batch
    info = json.loads((old/'diagnostics.json').read_text())['v5b']
    visible = np.array(info['query_aligned_stride5']['per_family_distinct_pairs'])>0
    assert visible.sum()==18
    kind = {}
    for key,order in tables.items():
        counts = []
        rms = []
        for i in range(0,96,3):
            assert q[i]==q[i+1]==q[i+2]
            v = order[q[i]]
            early = v[(v>=0)&(v<q[i]-10)]
            a = x[i:i+3,early]
            gaps = (a-a.roll(1,0)).abs().amax((1,2))
            counts.append(int((gaps>1e-4).sum()))
            rms.append(float((a-a.mean(0)).square().mean().sqrt()))
        kind[key] = dict(distinct_pairs=counts,rms=rms)
    return visible,kind


def timing(batch,models):
    base,x,q,tables = batch
    rows = torch.tensor([0])
    t = q[:1]
    _,ctx,pred,_ = le.read(base,rows,1)
    def ms(fn):
        for _ in range(5):
            fn()
        vals = []
        for _ in range(50):
            start = time.perf_counter()
            fn()
            vals.append((time.perf_counter()-start)*1000)
        return float(np.median(vals))
    out = {}
    for k in ('native','rate'):
        order = tables[k][t]
        order = order[order>=0].reshape(1,-1)
        pair = diverse(x[:1],order)
        a = rate.memory(x,rows,t,order)
        b = rate.memory(x,rows,t,pair)
        out[k] = dict(writes=order.shape[1],full_ms=ms(lambda:pred+models[k](ctx,a)),
                      diverse_ms=ms(lambda:diverse(x[:1],order)),bounded_ms=ms(lambda:pred+models[k](ctx,b)))
    return out


@torch.inference_mode()
def main():
    mode = sys.argv[1]
    assert mode in ('archived','matched')
    archive,old,folder,out = rate.locations()
    dest = out/f'{mode}.json'
    src = out/f'{mode}.npz'
    if dest.exists() or src.exists():
        raise FileExistsError(dest)
    start = time.perf_counter()
    batch = rate.data('validation')
    visible,diag = exposed(batch,old)
    obs = json.loads((out/'part_4.json').read_text())
    info = dict(mode=mode,job=os.environ['SLURM_JOB_ID'],torch=str(torch.__version__),
                source=rate.sha(Path(__file__)),utilities=rate.sha(Path(rate.__file__)),
                protocol=rate.sha(out/'protocol.md'),part=rate.sha(out/'part_4.json'),
                normalization=rate.sha(archive/'observation_scale.pt'),heads={},timings={},
                exposure=diag,early_rgb=obs['early_rgb_distinct'],counts={},results={},means={})
    stores = {}
    for slot,clock in enumerate(('ordinary','terminal')):
        cells = []
        parts = []
        for i,seed in enumerate(le.SEEDS):
            nets,hashes = adapters(mode,seed)
            info['heads'][seed] = hashes
            if slot==1:
                info['timings'][seed] = timing(batch,nets)
            scores,pieces,counts,raw = eval_clock(batch,nets,slot)
            if i==0:
                stores.update({clock+'_'+k:v for k,v in raw.items()})
                info['counts'][clock] = counts
            if mode=='archived':
                with np.load(old/'native_outcomes.npz',allow_pickle=False) as prior:
                    for new,name in dict(A0='A0',empty='empty',native_mask='mask',native_full='full',
                                         native_fifo='FIFO',native_endpoints='coverage',native_uniform='random').items():
                        np.testing.assert_allclose(scores[new],prior[f'{clock}_{name}'][3*i],rtol=0,atol=1e-6)
            cells.append(scores)
            parts.append(pieces)
            info['means'][f'{clock}_{seed}'] = {k:float(np.nanmean(v)) for k,v in scores.items()}
            print(clock,seed,info['means'][f'{clock}_{seed}'],flush=True)
        values = {k:np.stack([cell[k] for cell in cells]) for k in cells[0]}
        components = {k:np.stack([cell[k] for cell in parts]) for k in parts[0]}
        stores.update({clock+'_score_'+k:v for k,v in values.items()})
        stores.update({clock+'_components_'+k:v for k,v in components.items()})
        info['results'][clock] = metrics(values,components,visible)
    effects = info['results']['terminal']['effects']
    gate = {k:effects['rate_full_minus_'+k]['hi']<0 for k in ('A0','empty','rate_mask','rate_full_swap','native_full')}
    gate['preserved'] = info['results']['ordinary']['effects']['rate_full_minus_1.05A0']['hi']<0
    info['gate'] = gate
    stores['clock'] = batch[2].numpy()
    np.savez_compressed(src,**stores)
    info.update(array=rate.sha(src),seconds=time.perf_counter()-start)
    with dest.open('x') as f:
        f.write(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('gate',gate)


if __name__=='__main__':
    main()
