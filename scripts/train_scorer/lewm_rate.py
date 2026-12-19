"""Fit matched empty, native and full-rate LeWM residual heads on training tensors only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

from scripts.train_scorer import independent_lewm as le

NAME = 'lewm_rate_20261214'


def locations():
    archive, old = le.paths()
    return archive, old, archive.parent.parent/NAME, old.parent/NAME


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_order(clock, rate):
    order = []
    for tick in range(clock+1):
        if (clock-tick)%5:
            if rate:
                order.append(tick)
        elif tick >= 15:
            order.append(tick-15)
    assert len(set(order))==len(order)
    if rate:
        assert set(order)==set(range(clock+1))-{clock-10,clock-5,clock}
    else:
        assert order==list(range(clock%5,clock-10,5))
    return order


def schedule(q):
    width = int(q.max())-2
    result = {}
    for rate in (False,True):
        table = torch.full((int(q.max())+1,width),-1)
        for u in torch.unique(torch.cat((q-5,q))).tolist():
            times = write_order(u,rate)
            table[u,:len(times)] = torch.tensor(times)
        result['rate' if rate else 'native'] = table
    return result


def data(stage):
    archive, old, folder, out = locations()
    assert stage in ('train','validation')
    train = stage=='train'
    key = 'reader' if train else 'validation'
    orig = json.loads((old/f'native_{stage}.json').read_text())[key]
    assert sha(archive/f'{key}.pt')==orig['pack_sha256']
    base = le.data(archive,key,'cpu')
    scale = torch.load(archive/'observation_scale.pt',weights_only=True,map_location='cpu')
    size = len(base['q'])
    assert size==(2160 if train else 96)
    q = torch.full((size,),-1)
    x = torch.zeros((size,64,192))
    for part in (range(4) if train else (4,)):
        r = json.loads((out/f'part_{part}.json').read_text())
        path = folder/f'part_{part}.pt'
        assert r['protocol']==sha(out/'protocol.md') and r['config']==sha(out/'config.json')
        assert r['source']==sha(out.parents[1]/'scripts/prepare_data/lewm_rate.py')
        assert r['stage']==stage and r['native']==orig['pack_sha256'] and r['pack']==sha(path)
        packet = torch.load(path,map_location='cpu',weights_only=True)
        assert set(packet)=={'x','q'} and packet['x'].shape[-1]==192
        idx = torch.arange(part,size,4) if train else torch.arange(size)
        q[idx] = packet['q']
        x[idx,:packet['x'].shape[1]] = packet['x']
    assert (q>20).all() and (q<64).all() and torch.equal(q//5,base['q'])
    x = x[:,:int(q.max())+1]
    x = (x-scale['mean'])/scale['std']
    x.masked_fill_((torch.arange(x.shape[1])[None]>q[:,None])[:,:,None],0)
    for phase in range(5):
        idx = q%5==phase
        y = x[idx,phase::5]
        assert torch.equal(y,base['x'][idx,:y.shape[1]])
    if not train:
        a = base['act']
        assert torch.equal(a,a[::3].repeat_interleave(3,0))
        p = base['pred']
        torch.testing.assert_close(p,p[::3].repeat_interleave(3,0),rtol=0,atol=1e-4)
    return base,x,q,schedule(q)


def memory(x, rows, t, ids):
    valid = ids>=0
    ages = (t[:,None]-ids).float()/80
    z = torch.cat((le.dp.gather(x,rows,ids.clamp_min(0)),ages[...,None]),dim=-1)
    return z.masked_fill(~valid[...,None],0.), valid


def sample(order, noise, mode, clear, dropout):
    count = (order>=0).sum(1,keepdim=True)
    idx = noise.masked_fill(order<0,2.).topk(2,largest=False).indices.sort(1).values
    idx = torch.where(mode<.25,count-torch.tensor([2,1]),idx)
    idx = torch.where((mode>=.25)&(mode<.4),torch.cat((count*0,count-1),1),idx)
    ids = torch.full_like(order,-1)
    ids[:,:2] = order.gather(1,idx)
    ids = torch.where(mode>=.8,order,ids)
    return ids.masked_fill((clear<.15)|(dropout<.05),-1)


def fit(batch,seed,epochs=60):
    base,x,q,tables = batch
    begin = time.perf_counter()
    le.dp.seed_all(seed)
    master = le.Adapter()
    nets = {key:copy.deepcopy(master) for key in ('native','rate','empty')}
    init = le.dp.digest(master)
    assert all(le.dp.digest(v)==init for v in nets.values())
    opts = {key:le.dp.optimizer(v) for key,v in nets.items()}
    order_gen = torch.Generator().manual_seed(10000+seed)
    choices = torch.Generator().manual_seed(12000+seed)
    steps = 0
    losses = {k:[] for k in nets}
    for e in range(epochs):
        values = {k:[] for k in nets}
        for idx in torch.randperm(2*len(x),generator=order_gen).split(64):
            rows, slots = idx//2,idx%2
            _,ctx,pred,label = le.read(base,rows,slots)
            t = q[rows]+5*(slots-1)
            size = len(t),tables['rate'].shape[1]
            noise = [torch.rand(d,generator=choices) for d in (size,(len(t),1),(len(t),1),size)]
            for key,net in nets.items():
                if key=='empty':
                    ids = torch.full(size,-1)
                else:
                    ids = sample(tables[key][t],*noise)
                inputs = memory(x,rows,t,ids)
                loss = (pred+net(ctx,inputs)-label).square().mean()
                le.dp.step(loss,opts[key],net)
                values[key].append(float(loss.detach()))
            steps += 1
        for k in nets:
            losses[k].append(sum(values[k])/len(values[k]))
        if e%10==9:
            print('seed',seed,'epochs',e+1,'seconds',round(time.perf_counter()-begin,2))
    meta = dict(seed=seed,updates_each=steps,examples_each=epochs*len(x)*2,parameters=le.dp.nparams(master),
                init=init,final={k:le.dp.digest(v) for k,v in nets.items()},batch_loss_means=losses,
                epochs=epochs,seconds=time.perf_counter()-begin)
    return {k:le.dp.freeze(v) for k,v in nets.items()},meta


def main():
    sys.addaudithook(le.guard)
    part = int(sys.argv[1])
    seed = le.SEEDS[part]
    archive,old,folder,out = locations()
    dest = folder/f'fit_{seed}.pt'
    receipt = out/f'fit_{seed}.json'
    if dest.exists() or receipt.exists():
        raise FileExistsError(dest)
    batch = data('train')
    nets, report = fit(batch,seed)
    assert report['updates_each']==4080 and report['parameters']==271008
    torch.save({k:v.state_dict() for k,v in nets.items()},dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    report.update(job=os.environ['SLURM_JOB_ID'],array=os.environ['SLURM_ARRAY_JOB_ID'],torch=str(torch.__version__),
                  threads=torch.get_num_threads(),source=sha(Path(__file__)),protocol=sha(out/'protocol.md'),
                  normalization=sha(archive/'observation_scale.pt'),
                  parts=[sha(out/f'part_{i}.json') for i in range(4)],trained=sha(dest))
    with receipt.open('x') as fd:
        fd.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(seed,report['final'])


if __name__=='__main__':
    main()
