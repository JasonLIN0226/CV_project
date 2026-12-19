"""Price all legal two-view memories against observed fixture probes and train matched selectors."""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bounded_memory.environments.pusht.retention_pusht_cog import Scorer
from bounded_memory.environments.pusht.retention_pusht_cog import soft_target

B=2
R=4
T=15
FIRST=R+B
SEEDS=(17,29,43)
TRAIN_ROUTES=6
VAL_ROUTES=6


class SiteReader(nn.Module):
    """Probability of a positive probe from a single RGB view at a known site."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.GELU(),
                               nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.GELU(),
                               nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(384,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,rgb):
        return self.net(rgb).flatten()


def rooms(work,task):
    loaded={}
    for path in sorted((work/task).glob('FloorPlan*.npz')):
        number=int(path.stem.removeprefix('FloorPlan'))
        with np.load(path) as f: loaded[number]={k:f[k] for k in f.files}
    return loaded


def images(rgb):
    return torch.from_numpy(rgb.copy()).flatten(0,1).permute(0,3,1,2).float()/255


def fit_reader(worlds,seed):
    torch.manual_seed(seed)
    model=SiteReader()
    xs=[];ys=[]
    for room,w in worlds.items():
        if room>=21: continue
        xs.append(images(w['rgb']))
        # Single-view readout predicts which action will restore the intact goal.
        # Derive binary training targets from actual post-command states under both resets.
        outcome=w['after'][None]==w['probes'][:,None,:,None]
        label=np.stack((~outcome[...,0],outcome[...,1]),-1).mean(axis=(1,3))
        ys.append(torch.tensor(label.repeat(2,axis=1).reshape(-1),dtype=torch.float32))
    x,y=torch.cat(xs),torch.cat(ys)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(seed)
    for _ in range(45):
        for ix in torch.randperm(len(y),generator=rng).split(64):
            loss=nn.functional.binary_cross_entropy_with_logits(model(x[ix]),y[ix])
            opt.zero_grad();loss.backward();opt.step()
    # A separate measured sensitivity control prices views using a known all-zero calibration image.
    # Learn its likelihood on training rooms only. Deploying this control requires a calibration image per pose.
    def delta(w):
        x=w['rgb'].astype(np.float32)/255
        diff=np.abs(x-x[:1])
        return np.stack([np.mean(diff,axis=(-3,-2,-1)),np.quantile(diff,.95,axis=(-3,-2,-1)),
                         np.mean(diff[:,:,10:30,10:30],axis=(-3,-2,-1))],-1).astype(np.float32)
    train=torch.tensor(np.concatenate([delta(w).reshape(-1,3) for k,w in worlds.items() if k<21]))
    mu,scale=train.mean(0),train.std(0).clamp_min(.001)
    xcal=(train-mu)/scale
    calibration=nn.Linear(3,1)
    opt=torch.optim.LBFGS(calibration.parameters(),max_iter=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=nn.functional.binary_cross_entropy_with_logits(calibration(xcal)[:,0],y)+.01*calibration.weight.square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.inference_mode():
        for w in worlds.values():
            w['read']=model.eval()(images(w['rgb'])).sigmoid().numpy().reshape(8,6)
            w['cal']=calibration((torch.tensor(delta(w))-mu)/scale).sigmoid().numpy()[...,0]
    return model


def make_examples(worlds,split):
    rows=[]
    for room,w in worlds.items():
        if (room>=21)!=(split=='val'): continue
        nroute=VAL_ROUTES if split=='val' else TRAIN_ROUTES
        for route in range(nroute):
            rng=np.random.default_rng(81771+100*room+route)
            # Two passes cover three locations in a different order, then three revisits.
            visits=np.r_[rng.permutation(3),rng.permutation(3),rng.integers(3,size=4)]
            ref=2*visits+rng.integers(2,size=len(visits))
            # The four most recent samples at the terminal query all follow the common shuffle.
            views=np.r_[ref,np.full(T-len(ref),-1)]
            probes=rng.integers(3,size=(T,2))
            commands=rng.integers(2,size=(T,2));commands[-1]=[0,1]
            for mask in range(8):
                for target in range(3):
                    request=probes.copy();request[-1]=target
                    observed=w['after'][route%2,request,commands]==w['probes'][mask,request]
                    rows.append((room,route,mask,target,views,request,w['probes'][mask],commands,observed))
    if not rows: raise ValueError(f'No usable rooms in {split}')
    db={'room':np.array([r[0] for r in rows]),'route':np.array([r[1] for r in rows]),
            'mask':np.array([r[2] for r in rows]),'goal':np.array([r[3] for r in rows]),
            'view':np.stack([r[4] for r in rows]),'request':np.stack([r[5] for r in rows]),
            'state':np.stack([r[6] for r in rows]),'command':np.stack([r[7] for r in rows]),
            'outcome':np.stack([r[8] for r in rows])}
    # Ingestion can use ordinary RGB even after the shuffle, when the restored state is hidden.
    color=np.zeros((len(rows),T,6),np.float32)
    def stats(pic):
        return np.concatenate((pic.mean(axis=(-3,-2)),pic.std(axis=(-3,-2))),axis=-1).astype(np.float32)/255
    for rm,world in worlds.items():
        ix=np.where(db['room']==rm)[0]
        if not len(ix): continue
        color[ix,:10]=stats(world['rgb'])[db['mask'][ix,None],db['view'][ix,:10]]
        color[ix,10:]=stats(world['transit'])[db['route'][ix]%2]
    db['color']=color
    return db


def sensors(w,db,key='read',swap=False):
    v=db['view']
    p=np.full(v.shape,.5,np.float32)
    for k,world in w.items():
        for m in range(8):
            rows=np.where((db['room']==k)&(db['mask']==m))[0]
            if not len(rows): continue
            take=v[rows].clip(min=0)
            fw=m^(1<<db['goal'][rows]) if swap else np.full(len(rows),m)
            value=world[key][fw[:,None],take]
            p[rows]=np.where(v[rows]>=0,value,.5)
    return p


def forecasts(db,vals,clock,slots):
    # slots may be empty, shared across episodes, or different for every episode.
    rows=np.arange(len(vals))[:,None]
    s=np.broadcast_to(slots,(len(vals),np.shape(slots)[-1]))
    r=np.broadcast_to(np.arange(clock-R+1,clock+1),(len(vals),R))
    times=np.concatenate([s,r],axis=1)
    sites=np.where(db['view'][rows,times]>=0,db['view'][rows,times]//2,-1)
    value=vals[rows,times]
    match=sites[:,:,None]==db['request'][:,None,clock,:]
    count=match.sum(1)
    return np.where(count>0,(value[:,:,None]*match).sum(1)/np.maximum(count,1),.5)


def streaming_site_forecasts(db,values):
    n,length=values.shape
    rows=np.arange(n)
    totals=np.zeros((n,3),np.float32)
    counts=np.zeros((n,3),np.uint8)
    predictions=[]
    for t in range(length):
        valid=rows[db['view'][:,t]>=0]
        site=db['view'][valid,t]//2
        totals[valid,site]+=values[valid,t]
        counts[valid,site]+=1
        q=db['request'][:,t]
        observations=counts[rows[:,None],q]
        predictions.append(np.where(observations,totals[rows[:,None],q]/np.maximum(observations,1),.5))
    return predictions,counts


def frame_features(db,vals):
    seen=np.eye(4,dtype=np.float32)[np.where(db['view']>=0,db['view']//2,3)]
    val=vals[:,:,None]
    return np.concatenate((seen,db['color'],val,np.abs(val-.5)*2),-1)


def policy_input(f,rows,t,cand):
    cur=f[rows,t]
    recent=f[rows[:,None],t[:,None]+np.arange(1-R,1)].mean(1)
    past=f[rows[:,None],cand]
    ext=lambda a: np.broadcast_to(a[:,None],past.shape)
    return np.concatenate((past,past-ext(cur),ext(cur),ext(recent),
                           (np.log1p(t[:,None]-cand)/np.log(65))[:,:,None]),-1).astype(np.float32)


def pair_idx(i,j):
    return j*(j-1)//2+i


def tables(db,v):
    result=[]
    y=db['outcome']
    for t in range(FIRST,T):
        n=t-R+1
        costs=[]
        for j in range(1,n):
            for i in range(j):
                pred=forecasts(db,v,t,np.array([i,j]))
                success_pred=np.where(db['command'][:,t],pred,1-pred)
                costs.append(((success_pred-y[:,t])**2).mean(1))
        result.append(np.stack(costs,axis=1).astype(np.float32))
    return result


def continuations(costs,dense):
    held=costs[-1]*(.5 if dense else 1.)
    out=[held]
    for c in reversed(costs[:-1]):
        held=held[:,:c.shape[1]]+(c*.5/(len(costs)-1) if dense else 0.)
        out.append(held)
    return list(reversed(out))


def roll(f,rng,policy,model=None):
    n=len(f);rows=np.arange(n)
    mem=np.broadcast_to([0,1],(n,2)).copy()
    pools=[];paths=[]
    with torch.inference_mode():
        for t in range(FIRST,T):
            arrival=np.full(n,t-R)
            pool=np.column_stack((mem,arrival))
            if policy in ('learned','stochastic'):
                logits=model(torch.from_numpy(policy_input(f,rows,np.full(n,t),pool)))
                if policy=='learned': drop=logits.argmax(-1).numpy()
                else: drop=(rng.random((n,1))>logits.softmax(-1).numpy().cumsum(1)).sum(1).clip(max=2)
            elif policy=='fifo': drop=np.zeros(n,dtype=int)
            elif policy=='random': drop=rng.integers(3,size=n)
            else:
                loc=f[rows[:,None],pool,:4].argmax(-1)
                conf=f[rows[:,None],pool,-1]
                utility=[]
                for a,b in ((1,2),(0,2),(0,1)):
                    k,l=loc[:,a],loc[:,b]
                    coverage=(k<3).astype(float)+((l<3)&(k!=l)).astype(float)
                    utility.append(coverage+(.025*(conf[:,a]+conf[:,b]) if policy=='coverage' else 0.))
                drop=np.argmax(np.stack(utility,1),axis=1)
            pools.append(pool)
            mem=np.stack((pool[rows,(drop==0).astype(int)],
                          pool[rows,2-(drop==2).astype(int)]),axis=1)
            paths.append(mem)
    return pools,paths


def fit_targets(X,Y,seed):
    x,y=torch.from_numpy(np.concatenate(X)),torch.from_numpy(np.concatenate(Y))
    torch.manual_seed(seed)
    model=Scorer(hidden=48)
    model.phi[0]=nn.Linear(x.shape[-1],48)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(12):
        for ix in torch.randperm(len(x),generator=generator).split(1024):
            loss=-(y[ix]*model(x[ix]).log_softmax(-1)).sum(-1).mean()
            opt.zero_grad();loss.backward();opt.step()
    model.eval()
    return model


def fit_selector(db,values,costs,seed,dense,return_records=False):
    f=frame_features(db,values);held=continuations(costs,dense)
    rng=np.random.default_rng(seed)
    initial=[roll(f,rng,pol)[0] for pol in ('fifo','random','random','coverage','sites')]
    X=[];Y=[]
    model=None
    for rnd in range(3):
        for pools in (initial if rnd==0 else [roll(f,rng,'learned',model)[0]]):
            for ix,pool in enumerate(pools):
                rows=np.arange(len(f))
                i,j,a=pool.T
                cols=np.stack((pair_idx(j,a),pair_idx(i,a),pair_idx(i,j)),1)
                X.append(policy_input(f,rows,np.full(len(f),FIRST+ix),pool))
                Y.append(soft_target(held[ix][rows[:,None],cols]))
        model=fit_targets(X,Y,seed)
    if return_records:
        return model,torch.from_numpy(np.concatenate(X)),torch.from_numpy(np.concatenate(Y))
    return model


@torch.inference_mode()
def continuation_labels(f,costs,model,seed):
    n=len(f);rows=np.arange(n)
    pools=roll(f,np.random.default_rng(seed),'stochastic',model)[0]
    x=[];ys=[];future=None
    for k in range(len(costs)-1,-1,-1):
        t=FIRST+k
        w=np.array([1.,.5]) if t==T-1 else np.array([0.,.5/(len(costs)-1)])
        post=costs[k][:,:,None]*w
        if future is not None: post+=future
        i,j,a=pools[k].T
        idx=np.stack((pair_idx(j,a),pair_idx(i,a),pair_idx(i,j)),1)
        qs=post[rows[:,None],idx]
        x.append(policy_input(f,rows,np.full(n,t),pools[k]))
        ys.append([soft_target(qs[:,:,arm]) for arm in (0,1)])
        if k:
            pairs=np.array([(i,j,t-R) for j in range(1,t-R) for i in range(j)])
            i,j,a=pairs.T
            branch=np.stack((pair_idx(j,a),pair_idx(i,a),pair_idx(i,j)),1)
            future=np.zeros((n,len(pairs),2))
            for batch in np.array_split(rows,max(1,int(np.ceil(n*len(pairs)/8192)))):
                b=np.repeat(batch,len(pairs))
                xx=policy_input(f,b,np.full(len(b),t),np.tile(pairs,(len(batch),1)))
                policy=model(torch.from_numpy(xx)).softmax(-1).numpy().reshape(len(batch),len(pairs),3)
                future[batch]=(post[batch][:,branch]*policy[:,:,:,None]).sum(2)
    return x,ys


def evaluate(task,worlds,db,v,seed,models):
    f=frame_features(db,v);n=len(f);rows=np.arange(n)
    paths={k:roll(f,np.random.default_rng(seed+1),'learned',model)[1] for k,model in models.items()}
    for k in ('fifo','coverage','random'): paths[k]=roll(f,np.random.default_rng(seed+1),k)[1]
    cal=sensors(worlds,db,'cal')
    vals={'calibrated_cue':cal,'full_calibrated':cal,'dense_calibrated':cal,'wrong_cue':sensors(worlds,db,swap=True)}
    paths['dense_calibrated']=paths['dense']
    y=db['state'][rows,db['goal']]
    truth=db['outcome']
    stream,counts=streaming_site_forecasts(db,v)
    selections={};scores=[];dense_probability=None;dense_has_view=None
    for name in (*paths,'recent','full','site_summary','full_calibrated','oracle_cue','wrong_cue','calibrated_cue','oracle_state'):
        early=np.zeros(n)
        for k,t in enumerate(range(FIRST,T)):
            if name in paths: mem=paths[name][k]
            elif name in ('recent','site_summary'): mem=np.empty((n,0),int)
            elif name in ('full','full_calibrated'): mem=np.tile(np.arange(t-R+1),(n,1))
            else:
                # The annotated cue is a camera visit to the requested site. Sort by recency.
                # Padding with current/recent frames would give the reader unintended extra votes:
                # use the (neutral) zero-observation sentinel to implement absent slots.
                query=db['request'][:,t,0]
                seen=db['view'][:,:t-R+1]
                relevant=(seen>=0)&(seen//2==query[:,None])
                rank=np.where(relevant,np.arange(t-R+1),-1)
                mem=np.sort(rank,axis=1)[:,-2:]
                # Negative lookup indexes point to the common post-shuffle final view (no site).
            pred=stream[t] if name=='site_summary' else forecasts(db,vals.get(name,v),t,mem)
            if name=='full' and not np.allclose(stream[t],pred,rtol=0,atol=2e-7):
                raise ValueError('The running site summary disagrees with the full reader')
            if name=='oracle_state':
                pred=np.take_along_axis(db['state'],db['request'][:,t],axis=1).astype(float)
            success_pred=np.where(db['command'][:,t],pred,1-pred)
            loss=((success_pred-truth[:,t])**2).mean(1)
            if t<T-1: early+=loss
        p=pred[:,0]
        sites=db['view'][rows[:,None],mem] if mem.shape[1] else np.empty((n,0),int)
        hit=((sites>=0)&(sites//2==db['goal'][:,None])).any(1)
        if name=='site_summary': hit=counts[rows,db['goal']]>0
        early/=T-FIRST-1
        selections[name]=(p>=.5).astype(int)
        if name=='dense':
            dense_probability=p.copy()
            dense_has_view=hit.copy()
        for i in rows:
            scores.append(dict(task=task,seed=seed,room=int(db['room'][i]),episode=int(i),method=name,
                               final=float(loss[i]),early=float(early[i]),p=float(p[i]),
                               target=int(db['goal'][i]),hit=bool(hit[i]),correct=bool(selections[name][i]==y[i])))
    decisions=[]
    for i in rows:
        decisions.append(dict(task=task,seed=seed,room=f"FloorPlan{db['room'][i]}",episode=int(i),
                              target=int(db['goal'][i]),goal=int(y[i]),reset=int(db['route'][i]%2),
                              world=int(db['mask'][i]),route=int(db['route'][i]),
                              dense_probability=float(dense_probability[i]),dense_has_view=bool(dense_has_view[i]),
                              decisions={k:int(x[i]) for k,x in selections.items()}))
    return scores,decisions


@torch.inference_mode()
def audit_views(work):
    rows=[]
    for task in ('open','switch'):
        worlds=rooms(work,task)
        for seed in SEEDS:
            model=SiteReader()
            weights=torch.load(work/'fits'/task/f'seed_{seed}'/'models.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(weights['reader']);model.eval()
            for room,w in worlds.items():
                p=model(images(w['rgb'])).sigmoid().reshape(8,6).numpy()
                for site in range(3):
                    for negative in range(8):
                        if negative&(1<<site): continue
                        positive=negative|(1<<site)
                        for v in range(2*site,2*site+2):
                            a=w['rgb'][negative,v];b=w['rgb'][positive,v]
                            diff=np.abs(b.astype(np.int16)-a.astype(np.int16))
                            low=float(p[negative,v]);high=float(p[positive,v])
                            rows.append(dict(task=task,seed=seed,room=room,split='validation' if room>=21 else 'train',
                                             site=site,pose=v%2,negative_world=negative,
                                             pixel_identical=bool(np.all(diff==0)),mean_absolute_rgb=float(diff.mean()),
                                             negative_probability=low,positive_probability=high,
                                             correct_order=float(high>low)+.5*float(high==low),
                                             both_correct=low<.5 and high>=.5))
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('work','out'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--fit-index',type=int,choices=range(6))
    ap.add_argument('--assemble',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    tasks=('open','switch')
    for task_index,task in enumerate(tasks):
        if args.assemble or (args.fit_index is not None and task_index!=args.fit_index//len(SEEDS)):
            continue
        w=rooms(args.work,task)
        train=make_examples(w,'train');val=make_examples(w,'val')
        capture={str(room):json.loads((args.work/task/f'FloorPlan{room}.source').read_text()) for room in w}
        print(task,'rooms',list(w),'examples',len(train['goal']),len(val['goal']),flush=True)
        for seed_index,seed in enumerate(SEEDS):
            if args.fit_index is not None and seed_index!=args.fit_index%len(SEEDS): continue
            dest=args.out/f'{task}-{seed}.json'
            cache=args.work/'fits'/task/f'seed_{seed}'
            cache.mkdir(parents=True,exist_ok=True)
            replay=cache/'decisions.json'
            if dest.exists() and replay.exists() and (cache/'models.pt').exists():
                if json.loads(dest.read_text()).get('capture')==capture: continue
            reader=fit_reader(w,seed)
            v=sensors(w,train);cost=tables(train,v)
            models={k:fit_selector(train,v,cost,seed,k=='dense') for k in ('terminal','dense')}
            x,ys=continuation_labels(frame_features(train,v),cost,models['terminal'],seed)
            for arm,key in enumerate(('own_terminal','own_dense')):
                models[key]=fit_targets(x,[y[arm] for y in ys],seed)
            scores,dec=evaluate(task,w,val,sensors(w,val),seed,models)
            record=dict(task=task,seed=seed,capture=capture,train_rooms=sorted(set(train['room'].tolist())),
                        val_rooms=sorted(set(val['room'].tolist())),n_train=len(v),n_val=len(val['goal']),rows=scores)
            record['slurm_job']=os.environ.get('SLURM_JOB_ID')
            torch.save({'reader':reader.state_dict(),'selectors':{k:m.state_dict() for k,m in models.items()}},cache/'models.tmp')
            (cache/'models.tmp').replace(cache/'models.pt')
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record,separators=(',',':')));tmp.replace(dest)
            tmp=replay.with_suffix('.tmp');tmp.write_text(json.dumps(dec,separators=(',',':')));tmp.replace(replay)
            print(task,seed,'completed',flush=True)
    if args.fit_index is None:
        decisions=[]
        for task,seed in itertools.product(tasks,SEEDS):
            rows=json.loads((args.work/'fits'/task/f'seed_{seed}'/'decisions.json').read_text())
            if not rows or any(r['task']!=task or r['seed']!=seed for r in rows):
                raise ValueError(f'Mismatched deployment trials for {task}/{seed}')
            decisions.extend(rows)
        dest=args.out/'decisions.json';tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(decisions,separators=(',',':')));tmp.replace(dest)
        if args.assemble:
            dest=args.out/'view_audit.json';tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(audit_views(args.work),separators=(',',':')));tmp.replace(dest)


if __name__=='__main__':
    main()
