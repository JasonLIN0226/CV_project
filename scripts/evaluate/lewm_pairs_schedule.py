"""Choose fixed ordinal pairs on adapter training records only, keeping the full-rate head frozen."""
import json
import os
from pathlib import Path
import sys
import time

import torch

from scripts.evaluate import lewm_rate as ev

rate = ev.rate


def output():
    return rate.locations()[-1].parent/'lewm_pairs_20261214'


def candidates(order):
    return torch.triu_indices(order.shape[1],order.shape[1],1).T


def residuals(model,x,t,ctx,pred,target,rows,ids):
    memory = rate.memory(x,rows,t[rows],ids)
    return pred[rows]+model(ctx[rows],memory)-target[rows]


def fixed_schedule(model,batch,stream):
    begin = time.perf_counter()
    base,x,t,tables = batch
    rows = torch.arange(len(t))
    _,ctx,pred,target = ev.le.read(base,rows,1)
    wide = tables[stream][t]
    n = int((wide>=0).sum(1).min())
    order = wide[:,:n]
    assert (order>=0).all()
    pairs = candidates(order)
    losses = torch.zeros(len(pairs),dtype=torch.float64)
    for block in rows.split(32):
        rr = block.repeat_interleave(len(pairs))
        ii = order[block][:,pairs].reshape(-1,2)
        vals = []
        for r,ids in zip(rr.split(2048),ii.split(2048)):
            e = residuals(model,x,t,ctx,pred,target,r,ids)
            vals.append(e.double().square().mean(1))
        losses += torch.cat(vals).reshape(len(block),len(pairs)).sum(0)
    assert torch.isfinite(losses).all()
    return dict(positions=n,pairs=len(pairs),calls=len(pairs)*len(rows),mse=(losses/len(rows)).tolist(),
                seconds=time.perf_counter()-begin)


@torch.inference_mode()
def main():
    sys.addaudithook(ev.le.guard)
    seed = ev.le.SEEDS[int(sys.argv[1])]
    out = output()
    dest = out/f'schedule_{seed}.json'
    if dest.exists():
        raise FileExistsError(dest)
    batch = rate.data('train')
    models,hashes = ev.adapters('matched',seed)
    head = models['rate']
    assert not any(p.requires_grad for p in head.parameters())
    result = dict(job=os.environ['SLURM_JOB_ID'],seed=seed,weights=hashes['rate'],
                  script=rate.sha(Path(__file__)),protocol=rate.sha(out/'protocol.md'),
                  torch=str(torch.__version__),threads=torch.get_num_threads(),episodes=len(batch[2]))
    for stream in ('native','rate'):
        result[stream] = fixed_schedule(head,batch,stream)
        print(stream,seed,result[stream]['calls'],result[stream]['seconds'])
    with dest.open('x') as file:
        file.write(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
