"""G1. Compare discrete and continuous writes with 256 persistent bytes."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.train_scorer import room_feedback as H, room_exact_dp as D

MODES = ('rgb','encoded','chunk','pool','recurrent','hybrid','identifier')
MAC = 11*(128*64+64*96)+64*64+64*3
VISION_MAC = 20*20*16*3*25 + 10*10*24*16*9 + 384*32 + 32


def raw_bytes(worlds, db, val):
    assert np.array_equal(db['goal'],np.tile(np.arange(3),len(val)//3))
    for i in (1,2):
        for arr in (val,db['view'],db['color']):
            np.testing.assert_array_equal(arr[::3],arr[i::3])
    # Only the supplied image stream and visited waypoints are presented to the writer.
    ordered = []
    for i in range(0,len(db['goal']),3):
        world = worlds[db['room'][i]]
        photos = world['rgb'][db['mask'][i],db['view'][i,:10]]
        ordered.append(np.concatenate((photos,world['transit'][db['route'][i]%2,:2])))
    images = torch.from_numpy(np.stack(ordered)).flatten(0,1).permute(0,3,1,2).float()
    thumb = nn.functional.interpolate(images,size=(6,6),mode='area').round().byte().reshape(-1,12,108)
    view = db['view'][::3,:12]
    tags = np.stack([view//2==i for i in range(3)]+[np.where(view<0,0,2*(view%2)-1),
                     2*val[::3,:12]-1],axis=-1).astype(np.float32)
    raw = torch.cat((thumb,torch.from_numpy(tags).view(torch.uint8)),dim=2)
    assert raw.shape[-1] == 128 and raw.element_size() == 1
    return raw


def decode(raw):
    rgb = raw[...,:108].float().reshape(*raw.shape[:-1],3,3,2,3,2)
    means = rgb.mean(dim=(-3,-1)).flatten(-3)/127.5-1
    return torch.cat((means,raw[...,108:].contiguous().view(torch.float32)),dim=-1)


def chunk(token):
    colors = token[...,:27].reshape(*token.shape[:-1],3,3,3)
    return torch.cat((colors.mean(-3).flatten(-2),colors.mean((-2,-1))[...,:2],token[...,27:]),-1)


def dataset(worlds, split):
    db = H.make_examples(worlds,split)
    val = H.sensors(worlds,db)
    raw = raw_bytes(worlds,db,val)
    token = decode(raw)
    targets = torch.from_numpy(db['outcome'][:,-1,1].reshape(-1,3)).float()
    assert torch.equal(1-targets,torch.from_numpy(db['outcome'][:,-1,0].reshape(-1,3)).float())
    return db, val, raw, token, targets


class Store(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.route = nn.Sequential(nn.Linear(128,64), nn.GELU(),nn.Linear(64,96))
        self.head = nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,3))

    def packed_step(self, packed, arrival, recent, step):
        tokens = decode(packed) if packed is not None else torch.zeros(len(arrival),2,32)
        gates = self.route(torch.cat((tokens.flatten(1),decode(arrival),decode(recent)),1)).reshape(-1,3,32)
        if step==0:
            empty = torch.zeros_like(arrival)
            empty[:,:108]=torch.tensor([127,128]*54,dtype=torch.uint8)
            return torch.stack((arrival,empty),1),None
        if step==1:
            return torch.stack((packed[:,0],arrival),1),None
        drop = (gates.sum(-1)/32**.5).argmax(1)
        pool = torch.cat((packed,arrival[:,None]),1)
        return pool[torch.arange(3)[None,:]!=drop[:,None]].view(-1,2,128),drop

    @torch.no_grad()
    def packed_eval(self,raw,trace=False):
        packed, audit = None, []
        for t in range(11):
            packed, drop = self.packed_step(packed,raw[:,t],raw[:,t+1],t)
            assert packed.dtype == torch.uint8 and packed.shape==(len(raw),2,128)
            if trace and drop is not None:
                audit.append(drop)
            del drop
        p = self.head(decode(packed).flatten(1)).sigmoid()
        return (p,audit) if trace else p

    def forward(self, x, raw=None, trace=False):
        if self.mode=='rgb' and not torch.is_grad_enabled():
            return self.packed_eval(raw,trace)
        n = len(x)
        if self.mode == 'rgb' and raw is None:
            raise ValueError('Missing physical pixel records')
        packed = None
        mem = x.new_zeros(n,2,32)
        drops = []
        for t in range(11):
            now, recent = x[:,t], x[:,t+1]
            if self.mode=='rgb' and packed is not None:
                # Same forward values as reading serialised 128-byte slots. Retain
                # gradient to the accepted hard decisions in preceding steps.
                actual = decode(packed)
                if not torch.equal(actual,mem.detach()):
                    raise ValueError('Packed RGB differs from hard eviction')
                mem = actual+(mem-mem.detach())
            gates = self.route(torch.cat((mem.flatten(1),now,recent),1)).reshape(n,3,32)
            candidate = torch.cat((chunk(now),chunk(recent)),1) if self.mode=='chunk' else now
            if t<2:
                mem = torch.stack((candidate,mem[:,1]),1) if t==0 else torch.stack((mem[:,0],candidate),1)
                if self.mode=='rgb':
                    packed = torch.stack((raw[:,0],raw[:,0]),1) if t==0 else raw[:,:2].clone()
                    if t==0:
                        # An empty record decodes to zero color and zero tags.
                        packed[:,1,:108]=torch.tensor([127,128]*54,dtype=torch.uint8)
                        packed[:,1,108:]=0
                continue
            if self.mode in ('rgb','encoded','chunk'):
                logits = gates.sum(-1)/32**.5
                drop = logits.argmax(1)
                soft = logits.softmax(1)
                weights = nn.functional.one_hot(drop,3).float()+(soft-soft.detach())
                a,b = mem.unbind(1)
                choices = torch.stack((torch.stack((b,candidate),1),torch.stack((a,candidate),1),mem),1)
                mem = (choices*weights[:,:,None,None]).sum(1)
                if trace:
                    drops.append(drop)
                if self.mode=='rgb':
                    pool = torch.cat((packed,raw[:,t:t+1]),1)
                    packed = pool[torch.arange(3)[None,:]!=drop[:,None]].view(n,2,128)
            elif self.mode=='pool':
                alpha = (gates[:,:2]+gates[:,2:]).sigmoid()
                mem = mem + alpha*(now[:,None]-mem)
            else:
                if self.mode=='hybrid':
                    score = gates[:,0].sum(1,keepdim=True)/32**.5
                    p = score.sigmoid()
                    write = (score>=0).float()+(p-p.detach())
                    explicit = now*write+mem[:,0]*(1-write)
                    latent = torch.lerp(mem[:,1],(now+gates[:,2]).tanh(),gates[:,1].sigmoid())
                    mem = torch.stack((explicit,latent),1)
                elif self.mode=='recurrent':
                    mem = torch.lerp(mem,(now[:,None]+gates[:,2:]).tanh(),gates[:,:2].sigmoid())
                else:
                    raise ValueError(self.mode)
        if self.mode=='rgb':
            assert torch.equal(decode(packed),mem.detach())
        assert mem.shape[1:]==(2,32) and mem.element_size()==4
        predictions = self.head(mem.flatten(1)).sigmoid()
        return (predictions,drops) if trace else predictions


class Identifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))
        self.read=nn.Linear(1,1)

    def forward(self, x, raw=None):
        # For each location store one logit sum and one uint8 count.
        total = torch.zeros(len(x),3)
        count = torch.zeros(len(x),3,dtype=torch.uint8)
        for step in range(11):
            tag = x[:,step,27:30]
            total = total + self.score(x[:,step])*tag
            count = count + tag.byte()
        return self.read((total/count.clamp_min(1)).unsqueeze(-1)).squeeze(-1).sigmoid()


def fit(mode,seed,x,raw,y):
    torch.manual_seed(seed)
    model = Identifier() if mode=='identifier' else Store(mode)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    curve=[]
    start=time.perf_counter()
    for _ in range(30):
        losses = []
        for ix in torch.randperm(len(y),generator=rng).split(64):
            loss = (model(x[ix],raw[ix])-y[ix]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
    return model.eval(),curve,time.perf_counter()-start


@torch.enable_grad()
def tests():
    torch.manual_seed(17)
    rgb = torch.randint(256,(18,12,108),dtype=torch.uint8)
    raw = torch.cat((rgb,torch.rand(18,12,5).view(torch.uint8)),-1)
    x = decode(raw)
    first = Store('rgb')
    other = Store('encoded')
    other.load_state_dict(first.state_dict())
    a,da = first(x,raw,True)
    b,db = other(x,None,True)
    packed,dp = first.packed_eval(raw,True)
    assert torch.equal(a,packed) and all(torch.equal(i,j) for i,j in zip(dp,da))
    assert len(da)==9 and all(torch.equal(i,j) for i,j in zip(da,db))
    torch.testing.assert_close(a,b,atol=0.,rtol=0.)
    grads = [torch.autograd.grad(v.sum(),m.parameters()) for v,m in ((a,first),(b,other))]
    for g,h in zip(*grads):
        torch.testing.assert_close(g,h,atol=0.,rtol=0.)
    altered = raw.clone()
    altered[:,9:,:108] = 255-altered[:,9:,:108]
    _,dd = first(decode(altered),altered,True)
    assert all(torch.equal(i,j) for i,j in zip(da[:6],dd[:6]))
    for kind in MODES[:-1]:
        net=Store(kind)
        y=net(x,raw)
        assert y.shape==(18,3) and torch.isfinite(y).all()
        y.mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    print('Packed replay, paired derivatives, causal prefix and all six gradient tests passed')


def run(args):
    task,seed=('open','switch')[args.index//3],H.SEEDS[args.index%3]
    worlds = H.rooms(args.work,task)
    assert set(worlds)==set(range(1,17))|set(range(21,26))
    path = args.work/'fits'/task/f'seed_{seed}'/'models.pt'
    reader = H.SiteReader()
    reader.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['reader'])
    with torch.inference_mode():
        for w in worlds.values():
            w['read']=reader.eval()(H.images(w['rgb'])).sigmoid().reshape(8,6).numpy()
    _,_,raw,x,y = dataset(worlds,'train')
    db,v,vr,vx,vy = dataset(worlds,'val')
    assert len(y)==768 and len(vy)==240
    table = D.transitions(args.out.parent/'room_feedback_20261211/deployment.json')
    def evaluate(p):
        assert p.shape==(720,) and np.isfinite(p).all()
        truth = db['state'][np.arange(720),db['goal']]
        after = np.array([table[(task,r,z,g,c)] for r,z,g,c in zip(
            db['room'],db['route']%2,db['goal'],(p>=.5).astype(int))])
        np.testing.assert_array_equal(after==truth, ((p>=.5)==vy.numpy().flatten()))
        return dict(p=p.tolist(),correct=(after==truth).tolist(),
                    brier=((p-vy.numpy().flatten())**2).tolist())
    reports = {}
    args.save.mkdir(exist_ok=True,parents=True)
    for mode in MODES:
        net,curve,seconds = fit(mode,seed,x,raw,y)
        with torch.no_grad():
            p=net(vx,vr).flatten().numpy()
        dst=args.save/f'{task}-{seed}-{mode}.pt'
        torch.save(net.state_dict(),dst)
        ident=mode=='identifier'
        reports[mode]=dict(**evaluate(p),seconds=seconds,curve=curve,
            sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),state_bytes=15 if ident else 256,
            linear_mac=11*(32*16+16)+3 if ident else MAC,
            params=sum(t.numel() for t in net.parameters()),updates=360)
        if mode=='encoded':
            assert reports[mode]['p']==reports['rgb']['p'] and curve==reports['rgb']['curve']
        print(task,seed,mode,seconds,np.mean(reports[mode]['correct']))
    stream=H.streaming_site_forecasts(db,v)[0][-1][:,1]
    np.testing.assert_allclose(stream,H.forecasts(db,v,14,np.arange(11))[:,1],atol=1e-6)
    reports['streaming']=dict(**evaluate(stream),state_bytes=15,linear_mac=0,params=0,updates=0)
    rec=dict(task=task,seed=seed,job=os.environ.get('SLURM_JOB_ID'),world_sha256=hashlib.sha256(
        path.read_bytes()).hexdigest(),torch=torch.__version__,rooms=db['room'].tolist(),methods=reports)
    (args.out/f'g1-{task}-{seed}.json').write_text(json.dumps(rec,allow_nan=False)+'\n')


@torch.no_grad()
def audit(args):
    tests()
    records=[]
    for task,seed in itertools.product(('open','switch'), H.SEEDS):
        worlds = H.rooms(args.work,task)
        path = args.work/'fits'/task/f'seed_{seed}'/'models.pt'
        record=json.loads((args.out/f'g1-{task}-{seed}.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['world_sha256']
        reader=H.SiteReader()
        reader.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['reader'])
        for w in worlds.values():
            w['read']=reader.eval()(H.images(w['rgb'])).sigmoid().reshape(8,6).numpy()
        _,_,vr,vx,_=dataset(worlds,'val')
        decisions=[]
        for mode in ('rgb','encoded'):
            entry=record['methods'][mode]
            dst=args.save/f'{task}-{seed}-{mode}.pt'
            assert hashlib.sha256(dst.read_bytes()).hexdigest()==entry['sha256']
            net=Store(mode)
            net.load_state_dict(torch.load(dst,map_location='cpu',weights_only=True))
            predictions,drops=net.eval()(vx,vr,True)
            assert predictions.flatten().tolist()==entry['p']
            decisions.append(torch.stack(drops))
        assert decisions[0].shape==(9,240) and torch.equal(*decisions)
        records.append(dict(task=task,seed=seed,same_drops=decisions[0].numel(),predictions=720,
            packed_bytes=256,job=record['job']))
    (args.out/'g1_audit.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],
        records=records),indent=2)+'\n')
    print('Packed RGB replay PASS',records)


def aggregate(out):
    draws=np.array(list(itertools.product(range(5),repeat=5)))
    lines=['# Memory representation results','',
        '[Development protocol](representations.md) · [Training and comparison code](../../scripts/train_scorer/room_representation.py)','',
        'Success differences are percentage points against encoded eviction. Intervals resample five rooms, paired across the three seeds. Lower Brier is better. One physical transition per room, reset, request and selected command is shared by policies.','','| Task | Write rule | Success | Δ success [95%] | Brier | Δ Brier [95%] | State bytes | Fit seconds per seed |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    result={}
    for task in ('open','switch'):
        rec=[json.loads((out/f'g1-{task}-{s}.json').read_text()) for s in H.SEEDS]
        for s,item in zip(H.SEEDS,rec):
            assert item['task']==task and item['seed']==s
            np.testing.assert_array_equal(item['rooms'],np.repeat(np.arange(21,26),144))
        def get(mode):
            return np.array([[row['methods'][mode][m] for m in ('correct','brier')] for row in rec],
                            dtype=float).reshape(3,2,5,144).mean(-1)
        reference=get('encoded')
        result[task]={}
        for k in (*MODES,'streaming'):
            vals=get(k)
            diff=(vals-reference).mean(0)
            interval=np.quantile(diff[:,draws].mean(2),[.025,.975],axis=1)
            a,b=vals.mean((0,2))
            size=rec[0]['methods'][k]['state_bytes']
            sec=np.mean([r['methods'][k].get('seconds',0) for r in rec])
            lines.append(f'| {task} | {k} | {100*a:.2f}% | {100*diff[0].mean():+.2f} [{100*interval[0,0]:+.2f}, {100*interval[1,0]:+.2f}] | {b:.5f} | {diff[1].mean():+.5f} [{interval[0,1]:+.5f}, {interval[1,1]:+.5f}] | {size} | {sec:.1f} |')
            result[task][k]=dict(means=[a,b],seed_room=vals.tolist(),delta=diff.mean(1).tolist(),
                ci95=interval.T.tolist(),jobs=[r['job'] for r in rec],state_bytes=size)
    lines+=['',f'The six main systems use {MAC:,} dense multiply-accumulates per stream including the first two forced writes. The learned site estimator uses {11*(32*16+16)+3:,}. All systems share ten RGB site evaluations at {VISION_MAC:,} convolution and linear multiply-accumulates each. Values were cached once per distinct site image. Packing, pooling, nonlinearities and control flow are excluded. The two discrete pixel formats yielded identical training curves and final forecasts for all six fits. The 15-byte fixed map reproduced full-history forecasts within 0.000001.','',
        'These are end-to-end memory system comparisons with separately trained heads. The low-resolution RGB arm also stores site, viewpoint and a frozen image score. The comparison does not establish an advantage for full-resolution pixels, learned eviction alone or a new physical benchmark.']
    (out/'representation_results.md').write_text('\n'.join(lines)+'\n')
    (out/'representation_results.json').write_text(json.dumps(dict(seeds=H.SEEDS,metrics=['success','Brier'],
        job=os.environ['SLURM_JOB_ID'],tasks=result),indent=2,allow_nan=False)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['test','representation','aggregate','audit'])
    p.add_argument('--index',type=int,choices=range(6))
    for key in ('work','save','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if args.mode=='test':
        tests()
    elif args.mode=='representation':
        run(args)
    elif args.mode=='audit':
        audit(args)
    else:
        aggregate(args.out)
