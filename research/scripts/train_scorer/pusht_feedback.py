"""Matched PushT feedback timing. Frozen readers and all candidate costs are shared."""
import argparse
import fcntl
import json
import math
import os
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as nnf

from bounded_memory.environments.pusht import retention_pusht_cog as R
from bounded_memory.environments.pusht import train_pusht_cog_predictor as P
from bounded_memory.environments.pusht.corpora import VERSIONS

FIRST = P.R + P.B


def atomic_save(value, path):
    tmp = path.with_suffix(f'.{os.getpid()}.{os.environ.get("SLURM_JOB_ID", "local")}.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def get_data(args):
    directory = args.work / args.version / f'seed_{args.seed}'
    with np.load(directory/'pack.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = {k: torch.as_tensor(data[k], device=device)
         for k in ('p', 'actions', 'y', 'squared', 'gram', 'q')}
    corpus = VERSIONS[args.version]['corpus']
    archive = args.data_root / (corpus+'-ijepa')
    ck = torch.load(archive/'predictors'/f'seed_{args.seed}.pt', map_location='cpu', weights_only=False)
    reader = P.Predictor().to(device)
    reader.load_state_dict(ck['model'])
    return directory, data, d, reader.eval(), ck['bases'], archive


def reader_input(d, rows, clocks, index, donors=None):
    device = rows.device
    recent = clocks[:, None] + torch.arange(1-P.R, 1, device=device)
    actions = d['actions']
    present = torch.cat((d['p'][rows[:, None], recent], actions[rows[:, None], recent-1]), -1)
    future = actions[rows[:, None], clocks[:, None]+torch.arange(max(P.HORIZONS), device=device)]
    donor = rows if donors is None else donors
    slots = torch.cat((d['p'][donor[:, None], index], (clocks[:, None]-index)[:, :, None]/64,
                       actions[donor[:, None], (index-1).clamp_min(0)]), -1)
    return present.flatten(1), slots, future.flatten(1)


def mse(d, rows, clocks, coeff, dim):
    return ((coeff @ d['gram'] * coeff).sum(-1) - 2*(coeff*d['y'][rows, clocks]).sum(-1)
            + d['squared'][rows, clocks])/dim


def pair_id(i, j):
    # Insertion order means a pair retains its column at all later clocks.
    return j*(j-1)//2+i


def pairs(n, device):
    j,i = torch.tril_indices(n, n, offset=-1, device=device)
    return i,j


@torch.inference_mode()
def build_tables(args):
    directory, data, d, reader, bases, _ = get_data(args)
    device = d['p'].device
    dim = int(data['dim'])
    out = directory/'costs'
    out.mkdir(exist_ok=True)
    q = d['q']
    max_error = 0.
    for t in range(FIRST, int(q.max())+1):
        path = out/f'{t}.pt'
        if path.exists():
            continue
        n = t-P.R+1
        i,j = pairs(n, device)
        eligible = torch.where(q>=t)[0]
        table = torch.zeros((len(q),len(i),len(P.HORIZONS)), dtype=torch.float32)
        # Cache each view's slot representation, then apply the unmodified nonlinear readout.
        for rows in eligible.split(max(1,min(256,24576//len(i)))):
            clocks = torch.full_like(rows,t)
            idx = torch.arange(n,device=device).expand(len(rows),-1)
            present, slots, future = reader_input(d,rows,clocks,idx)
            he = reader.slot(slots)
            pr, fu = reader.present(present), reader.future(future)
            sampled = []
            for lo in range(0,len(i),max(1,8192//len(rows))):
                chunk = slice(lo,lo+max(1,8192//len(rows)))
                left,right = he[:,i[chunk]],he[:,j[chunk]]
                width = left.shape[1]
                inp = torch.cat((pr[:,None].expand(-1,width,-1), (left+right)/2,
                                 torch.maximum(left,right),fu[:,None].expand(-1,width,-1),
                                 pr.new_ones(len(rows),width,1)),-1)
                coeff = reader.trunk(inp).view(-1,2,P.RANK)
                rr = rows.repeat_interleave(width)
                loss = mse(d,rr,torch.full_like(rr,t),coeff,dim)
                sampled.append(loss.reshape(len(rows),width,2).cpu())
            table[rows.cpu()] = torch.cat(sampled,1)
        if not torch.isfinite(table).all():
            raise ValueError(f'Nonfinite cost at {t}')
        val_np = np.flatnonzero((data['split']=='validation') & (data['q']==t))[:2]
        for v in val_np:
            rows = torch.tensor([v],device=device)
            clocks = torch.full_like(rows,t)
            kept = torch.tensor([[0,n-1]],device=device)
            pr,sl,fu = reader_input(d,rows,clocks,kept)
            c = reader(pr,sl,torch.ones((1,2),device=device),fu).cpu()
            pos = np.flatnonzero(np.flatnonzero(data['split']=='validation')==v)[0]
            forecast = P.decode(c,torch.tensor(data['val_current'][pos:pos+1]),bases)
            observed = torch.tensor(data['val_future'][pos:pos+1])
            err = ((forecast-observed).square().mean(-1)-table[v,pair_id(0,n-1)]).abs().max().item()
            max_error = max(max_error,err)
            if err>5e-5: raise ValueError(f'Direct decoder mismatch {err}')
        atomic_save(table,path)
        if t%5==0: print(f'costs at clock {t} ({len(eligible)} episodes)',flush=True)
    print(f'All cost tables complete, maximum validation cross-check {max_error:.3g}', flush=True)


def features(d, rows, t, idx):
    cur = d['p'][rows,t]
    rec = d['p'][rows[:,None],t[:,None]+torch.arange(1-P.R,1,device=t.device)].mean(1)
    p = d['p'][rows[:,None],idx]
    extend = lambda x: x[:,None].expand(-1,idx.shape[1],-1)
    delta = t[:,None]-idx
    age = torch.log1p(delta.float() if t.device.type == 'mps' else delta)/math.log(65)
    return torch.cat((p,p-extend(cur),extend(cur),extend(rec),age[:,:,None],
                      d['actions'][rows[:,None],(idx-1).clamp_min(0)],extend(d['actions'][rows,t-1])), -1)


@torch.inference_mode()
def trace(d,rows,model,generator=None):
    mem = torch.tensor([0,1],device=rows.device).expand(len(rows),2)
    states, kept = [], []
    for t in range(FIRST,int(d['q'][rows].max())+1):
        times = torch.full_like(rows,t)
        pool = torch.cat((mem,(times-P.R)[:,None]),1)
        logits = model(features(d,rows,times,pool))
        drop = (logits.argmax(1) if generator is None else
                torch.multinomial(logits.softmax(-1),1,generator=generator)[:,0])
        fi = (drop==0).long()
        se = 2-(drop==2).long()
        mem = torch.stack((pool.gather(1,fi[:,None])[:,0],pool.gather(1,se[:,None])[:,0]),1)
        states.append(pool)
        kept.append(mem)
    return torch.stack(states,1),torch.stack(kept,1)


def behavior_states(data, rows, rng):
    update = R.load_online_rules()
    collected = []
    for policy in R.BEHAVIOURS:
        for row in rows:
            e={'query_frame':int(data['q'][row]), 'actions':data['actions'][row]}
            path=[]
            R.rollout(e,data['p'][row],policy,rng,update,record=path)
            which=sorted(set(rng.choice(len(path),min(12,len(path)),replace=False)) | {len(path)-1})
            collected.extend((row,path[k][0],*path[k][1]) for k in which)
    # The original label function groups per episode before fitting.
    return np.asarray(sorted(collected,key=lambda x:x[0]),dtype=np.int64)


def own_states(d,rows,model,rng,generator=None):
    result=[]
    for batch in rows.split(128):
        paths=trace(d,batch,model,generator)[0].cpu().numpy()
        for row,path,q in zip(batch.tolist(),paths,d['q'][batch].tolist()):
            count=q-FIRST+1
            which=sorted(set(rng.choice(count,min(12,count),replace=False)) | {count-1})
            result.extend((row,FIRST+k,*path[k]) for k in which)
    return np.array(result,dtype=np.int64)


def held_costs(directory, q, dense, gate=None):
    device=q.device
    n=len(q)
    out={}
    carry=None
    for t in range(int(q.max()),FIRST-1,-1):
        stage=torch.load(directory/'costs'/f'{t}.pt',map_location='cpu',weights_only=True).to(device)
        val=stage.mean(-1)
        early=val if gate is None else torch.where(gate[0][t],stage,gate[1][:,t,None,:]).mean(-1)
        terminal=(q==t)[:,None]
        w=torch.where(q[:,None]>t, .5/(q[:,None]-FIRST).clamp_min(1),0.) if dense else 0.
        final=torch.where(q[:,None]>FIRST,.5,1.) if dense else 1.
        carry=val*terminal*final + early*w + (carry[:,:val.shape[1]] if carry is not None else 0.)
        out[t]=carry
    return out


def targets(costs, states):
    labels = torch.empty((len(states),3),device=states.device)
    for clock in costs:
        ix=torch.where(states[:,1]==clock)[0]
        r,_,i,j,a=states[ix].T
        col=torch.stack((pair_id(j,a),pair_id(i,a),pair_id(i,j)),1)
        c=costs[clock][r[:,None],col]
        labels[ix]=torch.softmax(-(c-c.mean(1,keepdim=True))/c.std(1,keepdim=True,unbiased=False).clamp_min(1e-6),dim=-1)
    return labels


def fit(d, states, y, seed, epochs):
    device=d['p'].device
    torch.manual_seed(seed)
    model=R.Scorer().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(seed)
    # These causal features are shared across all epochs in the fit.
    x=torch.cat([features(d,s[:,0],s[:,1],s[:,2:]) for s in states.split(4096)])
    for epoch in range(epochs):
        for ix in torch.randperm(len(y),generator=gen).to(device).split(1024):
            loss=-(y[ix]*model(x[ix]).log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def train(args,fit_root=None,gate=None):
    directory,data,d,_,_,archive=get_data(args)
    fit_root=directory if fit_root is None else fit_root
    fit_root.mkdir(parents=True,exist_ok=True)
    device=d['p'].device
    rows=np.flatnonzero(data['split']=='train')
    rng=np.random.default_rng(args.seed)
    model=None
    costs=held_costs(directory,d['q'],args.arm!='terminal',gate)
    X=Y=None
    for rnd in range(3):
        ck=fit_root/f'{args.arm}-round{rnd}.pt'
        if ck.exists():
            saved=torch.load(ck,map_location=device,weights_only=False)
            model=R.Scorer().to(device).eval()
            model.load_state_dict(saved['model'])
            X,Y=saved['x'],saved['y']
            rng.bit_generator.state=saved['rng']
            continue
        states=(behavior_states(data,rows,rng) if rnd==0 else
                own_states(d,torch.as_tensor(rows,device=device),model,rng))
        s=torch.as_tensor(states,device=device)
        y=targets(costs,s)
        X=s if X is None else torch.cat((X,s))
        Y=y if Y is None else torch.cat((Y,y))
        model=fit(d,X,Y,args.seed,30)
        atomic_save(dict(model=model.state_dict(),x=X,y=Y,rng=rng.bit_generator.state),ck)
        print(f'{args.arm} {args.version} seed {args.seed} completed round {rnd}, states {len(X)}',flush=True)
    atomic_save(model.cpu().state_dict(),fit_root/f'{args.arm}.pt')




def all_logits(model,x,i,j):
    # The archived scorer applies an identical embedding to each item, then mean pools.
    # Factor the first head layer before expanding to the three candidates of each pair.
    h=model.phi(x)
    wi,wp=model.head[0].weight.chunk(2,dim=1)
    direct=nnf.linear(h,wi,model.head[0].bias)
    shared=nnf.linear(h,wp)/3
    pool=shared[:,i]+shared[:,j]+shared[:,-1:]
    return torch.stack([model.head[2](model.head[1](term+pool))[:,:,0]
                        for term in (direct[:,i],direct[:,j],direct[:,-1:])],-1)


@torch.inference_mode()
def stochastic_labels(directory,d,rows,model,states):
    device=rows.device
    q=d['q'][rows]
    inverse=torch.full_like(d['q'],-1)
    inverse[rows]=torch.arange(len(rows),device=device)
    Y=torch.empty((len(states),3,2),device=device)
    next_value=None
    n_checked=0
    for t in range(int(q.max()),FIRST-1,-1):
        n=t-P.R+1
        cost=torch.load(directory/'costs'/f'{t}.pt',map_location='cpu',weights_only=True)[rows.cpu()].mean(-1).to(device)
        term=(q==t).float()
        dense=term*torch.where(q>FIRST,.5,1.)+(q>t)*.5/(q-FIRST).clamp_min(1)
        post=cost[:,:,None]*torch.stack((term,dense),1)[:,None,:]
        if next_value is not None: post+=next_value
        ix=torch.where(states[:,1]==t)[0]
        rr,_,i,j,a=states[ix].T
        branch=torch.stack((pair_id(j,a),pair_id(i,a),pair_id(i,j)),1)
        Y[ix]=post[inverse[rr,None],branch]
        if t==FIRST: break
        i,j=pairs(n-1,device)
        a=torch.full_like(i,n-1)
        branch=torch.stack((pair_id(j,a),pair_id(i,a),pair_id(i,j)),1)
        next_value=torch.zeros(len(rows),len(i),2,device=device)
        batch=max(1,min(128,8192//len(i)))
        for local in torch.where(q>=t)[0].split(batch):
            ids=rows[local]
            clocks=torch.full_like(ids,t)
            items=features(d,ids,clocks,torch.arange(n,device=device).expand(len(ids),-1))
            logit=all_logits(model,items,i,j)
            if n_checked<5:
                which=torch.stack((i[:3],j[:3],a[:3]),1)
                direct=model(items[0,which])
                if not torch.allclose(direct,logit[0,:len(which)],atol=5e-5,rtol=1e-5):
                    raise ValueError('Factored scorer changed action logits')
                n_checked+=1
            next_value[local]=(post[local][:,branch]*logit.softmax(-1)[:,:,:,None]).sum(2)
        if t%10==0: print('exact continuation at clock',t,flush=True)
    Y=-(Y-Y.mean(1,keepdim=True))/Y.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
    return Y.softmax(1)


def improve(args):
    directory,data,d,_,_,archive=get_data(args)
    device=d['p'].device
    model=R.Scorer().to(device).eval()
    w=torch.load(archive/'scorers'/f'seed_{args.seed}.pt',map_location=device,weights_only=False)
    model.load_state_dict(w.get('scorer',w))
    rows=torch.as_tensor(np.flatnonzero(data['split']=='train'),device=device)
    generator=torch.Generator(device=device).manual_seed(args.seed)
    states=own_states(d,rows,model,np.random.default_rng(args.seed),generator)
    states=torch.as_tensor(states,device=device)
    Y=stochastic_labels(directory,d,rows,model,states)
    for hi,name in enumerate(('own_terminal','own_dense')):
        fitted=fit(d,states,Y[:,:,hi],args.seed,30)
        atomic_save(fitted.cpu().state_dict(),directory/(name+'.pt'))
    print('completed one exact stochastic policy improvement on',len(states),'shared states',flush=True)


def credit_audit(val_costs,clocks,pools,marker):
    n=len(clocks); rows=np.arange(n)
    terminal=None; dense=None; recorded=[]
    for t in sorted(val_costs,reverse=True):
        here=val_costs[t].mean(-1).numpy()
        w=here.shape[1]
        final=(clocks==t)[:,None]
        base=here*final
        add=base*np.where(clocks[:,None]>FIRST,.5,1)+here*(clocks[:,None]>t)*.5/np.maximum(clocks[:,None]-FIRST,1)
        terminal=base+(terminal[:,:w] if terminal is not None else 0.)
        dense=add+(dense[:,:w] if dense is not None else 0.)
        active=clocks>t
        if not active.any(): continue
        idx=rows[active]
        pool=pools[idx,t-FIRST]
        i,j,a=pool.T
        branch=np.stack((pair_id(j,a),pair_id(i,a),pair_id(i,j)),1)
        tq=terminal[idx[:,None],branch];dq=dense[idx[:,None],branch]
        da=dq.argmin(1);ta=tq.argmin(1); ar=np.arange(len(idx))
        regret=tq[ar,da]-tq[ar,ta]
        # Cost-changing disagreements exclude numerical or outcome-equivalent ties.
        fullcue=marker[idx[:,None],pool]
        for z,r in enumerate(idx):
            recorded.append((r,float(regret[z]),bool(regret[z]>1e-6),bool(fullcue[z,da[z]]),
                             bool(fullcue[z,ta[z]]),bool(fullcue[z].any())))
    rec=np.array(recorded)
    has=rec[:,5].astype(bool)
    return dict(decisions=len(rec),fraction_strict_terminal_regret=float(rec[:,2].mean()),
                mean_terminal_regret=float(rec[:,1].mean()),pools_with_marker=int(has.sum()),
                dense_drops_marker_when_available=float(rec[has,3].mean()),
                terminal_drops_marker_when_available=float(rec[has,4].mean()))


@torch.inference_mode()
def evaluate(args):
    directory,data,d,reader,bases,archive=get_data(args)
    canonical=(directory/'canonical'/'complete.json').is_file()
    fitted=directory/'canonical' if canonical else directory
    device=d['p'].device
    val=np.flatnonzero(data['split']=='validation')
    rows=torch.as_tensor(val,device=device)
    q=d['q'][rows]
    end=(q-FIRST).cpu().numpy()
    families=data['family'][val]
    truth=data['val_future']
    current=torch.tensor(data['val_current'])
    groups=[np.flatnonzero(families==f) for f in np.unique(families)]
    assert all(len(g)==3 for g in groups)
    siblings=np.arange(len(val))
    for g in groups: siblings[g]=np.roll(g,-1)
    rec=data['val_recent']
    actions=np.stack([data['actions'][r,t:t+12] for r,t in zip(val,q.tolist())])
    recent_max=max(float(np.max(np.abs(rec[g]-rec[g[0]]))) for g in groups)
    action_max=max(float(np.max(np.abs(actions[g]-actions[g[0]]))) for g in groups)
    present_actions=np.stack([data['actions'][r,t-P.R:t] for r,t in zip(val,q.tolist())])
    present_max=max(float(np.max(np.abs(present_actions[g]-present_actions[g[0]]))) for g in groups)
    aligned=sum(bool(np.all(data['marker'][val[g]]==data['marker'][val[g[0]]])) for g in groups)
    floor=np.stack([np.mean((truth[g]-truth[g].mean(0))**2,axis=(0,2)) for g in groups]).mean(0)
    diag={'recent_max_abs_sibling_difference':recent_max,'future_action_max_abs_sibling_difference':action_max,
          'recent_action_max_abs_sibling_difference':present_max,'families_with_aligned_marker_clocks':aligned,
          'within_family_future_variance_h6_h12':floor.tolist()}
    policy={}
    checkpoints=[('released',archive/'scorers'/f'seed_{args.seed}.pt')]
    checkpoints.extend((k,fitted/(k+'.pt')) for k in ('terminal','dense'))
    if getattr(args,'canonical',False) and not canonical: raise ValueError('Missing matched training receipt')
    gate_path=directory/'clock-gate.pt'
    gate=None
    if gate_path.exists() and (directory/'canonical'/'gated.pt').exists():
        gate=torch.load(gate_path,map_location=device,weights_only=True)
        checkpoints.append(('gated',directory/'canonical'/'gated.pt'))
    if args.with_own: checkpoints.extend((k,directory/(k+'.pt')) for k in ('own_terminal','own_dense'))
    for key,ck in checkpoints:
        model=R.Scorer().to(device).eval()
        w=torch.load(ck,map_location=device,weights_only=False)
        model.load_state_dict(w.get('scorer',w))
        pools,path=trace(d,rows,model)
        policy[key]=path.cpu().numpy()
        if key=='released': release_pools=pools.cpu().numpy()
    markers=data['marker'][val]
    val_costs={t:torch.load(directory/'costs'/f'{t}.pt',map_location='cpu',weights_only=True)[val]
               for t in range(FIRST,int(q.max())+1)}
    diag['training_target_audit_on_released_prefixes']=credit_audit(val_costs,q.cpu().numpy(),release_pools,markers)
    metrics={}
    for name in (*policy,'recent','fifo','marker','wrong_marker','best_pair'):
        early=np.zeros((len(val),2),np.float64)
        calibrated_early=np.zeros_like(early)
        final=np.empty((len(val),2),np.float64)
        preds=np.empty_like(truth)
        kept=[None]*len(val)
        for t in range(FIRST,int(q.max())+1):
            indexes=np.flatnonzero(data['q'][val]>=t)
            rr=rows[indexes]
            clocks=torch.full_like(rr,t)
            n=t-P.R+1
            count=len(rr)
            mem=np.zeros((count,2),np.int64)
            masks=np.ones((count,2),np.float32)
            donors=None
            if name in policy: mem[:]=policy[name][indexes,t-FIRST]
            elif name=='fifo': mem[:]=[n-2,n-1]
            elif name=='recent': masks[:]=0
            elif name=='best_pair':
                best=val_costs[t][indexes].mean(-1).argmin(-1)
                left,right=pairs(n,'cpu')
                mem[:]=torch.stack((left[best],right[best]),1).numpy()
            else:
                if name=='wrong_marker': donors=rows[siblings[indexes]]
                for k,local in enumerate(indexes):
                    source=siblings[local] if donors is not None else local
                    times=np.flatnonzero(markers[source,:n])
                    times=times[[0,-1]] if len(times)>1 else times
                    masks[k,len(times):]=0
                    mem[k,:len(times)]=times
            idx=torch.as_tensor(mem,device=device)
            pr,sl,fu=reader_input(d,rr,clocks,idx,donors)
            coeff=reader(pr,sl,torch.as_tensor(masks,device=device),fu)
            err=mse(d,rr,clocks,coeff,int(data['dim'])).cpu().numpy()
            ending=end[indexes]==t-FIRST
            early[indexes[~ending]]+=err[~ending]
            if gate is not None:
                cal=np.where(gate['enabled'][t].cpu().numpy(),err,gate['recent'][rr,t].cpu().numpy())
                calibrated_early[indexes[~ending]]+=cal[~ending]
            fi=indexes[ending]
            if len(fi):
                final[fi]=err[ending]
                preds[fi]=P.decode(coeff.cpu()[ending],current[fi],bases).numpy()
                for k,row in zip(np.flatnonzero(ending),fi): kept[row]=mem[k,masks[k].astype(bool)].tolist()
        early/=np.maximum(end[:,None],1)
        actual=((preds-truth)**2).mean(-1)
        if np.max(np.abs(actual-final))>5e-5: raise ValueError('Inconsistent direct prediction error')
        identified=np.zeros((len(val),2),bool)
        for g in groups:
            dist=((preds[g,None]-truth[None,g])**2).mean(-1)
            identified[g]=dist.argmin(1)==np.arange(len(g))[:,None]
        hit=[int(sum(bool(markers[i,k]) for k in frames)) for i,frames in enumerate(kept)]
        metrics[name]=dict(final=final.tolist(),early=early.tolist(),kept=kept,markers_kept=hit,
                           sibling_correct=identified.tolist())
        if gate is not None:
            metrics[name]['calibrated_early']=(calibrated_early/np.maximum(end[:,None],1)).tolist()
    path=Path(__file__).resolve().parents[2]/'runs/matched_targets_20261210/pusht'/args.version/f'seed_{args.seed}'/'controls.json'
    orig=json.loads(path.read_text())['episodes_by_method']['deletion_cost']
    lookup={name:i for i,name in enumerate(orig['id'])}
    order=[lookup[e] for e in data['id'][val]]
    archived=np.stack([np.asarray(orig[f'h{h}_mse'])[order] for h in P.HORIZONS],1)
    diag['release_equal_pairs']=sum(metrics['released']['kept'][i]==orig['kept'][j] for i,j in enumerate(order))
    diag['release_max_mse_difference']=float(np.max(np.abs(archived-metrics['released']['final'])))
    if diag['release_equal_pairs']!=len(val) or diag['release_max_mse_difference']>5e-5:
        raise ValueError(f'Released selector replay differed: {diag}')
    out=args.out/args.version/f'seed_{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    train_q=data['q'][data['split']=='train']
    all_calls=sum(int(np.sum(train_q>=t))*math.comb(t-P.R+1,2) for t in range(FIRST,int(train_q.max())+1))
    terminal_calls=sum(math.comb(int(t)-P.R+1,2) for t in train_q)
    result=dict(matched_training=json.loads((fitted/'complete.json').read_text()) if canonical else None,
                table_forecasts_train=all_calls,final_pair_forecasts_train=terminal_calls,
                seed=args.seed,version=args.version,ids=data['id'][val].tolist(),family=families.tolist(),
                clocks=q.tolist(),diagnostics=diag,methods=metrics,slurm=os.environ.get('SLURM_JOB_ID'),
                train_episodes=int(np.sum(data['split']=='train')),validation_episodes=len(val))
    with (directory/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        final_path=out/'results.json'
        if final_path.exists():
            previous=json.loads(final_path.read_text())
            if previous.get('matched_training') and not canonical: return
            if 'gated' in previous['methods'] and 'gated' not in result['methods']:
                result['methods']['gated']=previous['methods']['gated']
            if not args.with_own and 'own_dense' in previous['methods']:
                for name in ('own_dense','own_terminal'): result['methods'][name]=previous['methods'][name]
        tmp=out/'results.tmp'
        tmp.write_text(json.dumps(result))
        tmp.replace(final_path)
    print(args.version,args.seed,diag,{k:np.mean(v['final']) for k,v in metrics.items()},flush=True)

def paired_fit(args):
    directory=args.work/args.version/f'seed_{args.seed}'/'canonical'
    directory.mkdir(parents=True,exist_ok=True)
    if torch.cuda.is_available(): raise ValueError('Canonical fits use the CPU implementation for both arms')
    with (directory/'paired.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (directory/'complete.json').exists():
            root=directory/('attempt-'+str(os.environ.get('SLURM_JOB_ID','local'))) if args.fresh_pair else directory
            for arm in ('terminal','dense'):
                args.arm=arm
                if not (root/(arm+'.pt')).exists(): train(args,root)
            if root!=directory:
                for arm in ('terminal','dense'):
                    temp=directory/(arm+'.new')
                    shutil.copyfile(root/(arm+'.pt'),temp);temp.replace(directory/(arm+'.pt'))
            receipt=dict(torch=torch.__version__,numpy=np.__version__,device='cpu',cpus=torch.get_num_threads(),
                         host=platform.node(),job=os.environ.get('SLURM_JOB_ID'))
            tmp=directory/'receipt.tmp'
            tmp.write_text(json.dumps(receipt));tmp.replace(directory/'complete.json')
    args.canonical=True
    args.with_own=all((directory.parent/(arm+'.pt')).is_file() for arm in ('own_dense','own_terminal'))
    evaluate(args)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('tables','train','improve','evaluate','paired'))
    for key in ('data-root','work','out'): ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--version',required=True); ap.add_argument('--seed',required=True,type=int)
    ap.add_argument('--arm',choices=('terminal','dense'),default='terminal')
    ap.add_argument('--with-own',action='store_true')
    ap.add_argument('--fresh-pair',action='store_true')
    args=ap.parse_args()
    if args.stage=='tables': build_tables(args)
    elif args.stage=='paired': paired_fit(args)
    elif args.stage in ('train','improve'):
        directory=args.work/args.version/f'seed_{args.seed}'
        key=args.arm if args.stage=='train' else 'own'
        with (directory/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            expected=[args.arm] if args.stage=='train' else ['own_terminal','own_dense']
            if all((directory/(k+'.pt')).exists() for k in expected):
                print('reusing completed',key,flush=True)
            elif args.stage=='train': train(args)
            else: improve(args)
    else: evaluate(args)


if __name__=='__main__':
    main()
