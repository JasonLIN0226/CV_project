"""Numerical check of arbitrary slot counts on actual PushT training inputs."""
import json
import math
from pathlib import Path

import torch

from bounded_memory.methods import sampled_risk as G
from scripts.train_scorer import acquisition_sparse_run as R


def grad(net,loss):
    return torch.cat([p.flatten() for p in torch.autograd.grad(loss.mean(),tuple(net.parameters()))])


def audit():
    device = torch.device('cpu')
    torch.set_num_threads(1)
    R.guards()
    work = R.ROOT/'build/acquisition_crossover_local_20261212'
    root,base,adapter,meta = R.package(work,'v5b',17,device)
    stream,labels = R.batch(work,'v5b','train',root,base,adapter,device)
    rows = (stream.stops==56).nonzero(as_tuple=True)[0][:4]
    assert len(rows)==4
    torch.manual_seed(113)
    model = R.F.R.Scorer()
    A = R.A
    paths = 16
    records = {}
    for budget in (1,2,4,8):
        first = A.R+budget
        steps = 57-first
        weights = torch.full((steps,),.5/(steps-1))
        weights[-1] = .5
        tape = torch.rand(steps,len(rows),paths,generator=torch.Generator().manual_seed(51113))
        calls = []
        def logits(r,t,pool):
            return model(A.features(stream.d,r,t+first,pool))
        def cost(r,t,kept):
            clock = t+first
            assert kept.shape==(len(r),budget)
            assert (kept[:,1:]>kept[:,:-1]).all() and (kept[:,-1]<=clock-A.R).all()
            calls.append(len(r))
            ctx = A.context(stream.d,r,clock)
            present = torch.ones_like(kept,dtype=torch.bool)
            slots = A.slots(stream.d,r,clock,kept,present)
            coeff = base(ctx)+adapter(ctx,slots,present)
            return A.mse(coeff,stream.y['y'][r,clock],stream.y['squared'][r,clock],stream.b).mean(1)
        args = dict(budget=budget,paths=paths,tape=tape)
        a = G.sampled_risk(logits,cost,rows,weights,deduplicate=True,**args)
        ga = grad(model,a.loss)
        b = G.sampled_risk(logits,cost,rows,weights,deduplicate=False,**args)
        gb = grad(model,b.loss)
        final = G.greedy_memory(logits,rows,budget=budget,steps=steps)
        assert calls==[a.forecasts,b.forecasts] and a.forecasts<=b.forecasts==steps*paths*len(rows)
        assert ga.norm()>0 and torch.isfinite(ga).all()
        torch.testing.assert_close(a.returns,b.returns,atol=3e-6,rtol=1e-5)
        torch.testing.assert_close(ga,gb,atol=5e-6,rtol=1e-4)
        rec = dict(steps=steps,logical_dense=len(rows)*(math.comb(54,budget+1)-1),
                   sampled=b.forecasts,unique=a.forecasts,max_abs_grad=float((ga-gb).abs().max()),
                   grad_norm=float(ga.norm()), final=final.tolist())
        if budget==2:
            obj,risk,logp = stream.estimate(model,rows,tape)
            ref = grad(model,obj)
            torch.testing.assert_close(ga,ref,atol=5e-6,rtol=1e-4)
            torch.testing.assert_close(a.returns[0],risk,atol=3e-6,rtol=1e-5)
            torch.testing.assert_close(a.log_prob,logp)
            torch.testing.assert_close(final,stream.greedy(model,rows)[1][:,-1])
            rec['two_slot_max_abs_grad'] = float((ga-ref).abs().max())
        records[budget] = rec
    files = [Path(m.__file__) for m in (G,R,R.Z,A)] + [Path(__file__)]
    return dict(orders=rows.tolist(),paths=paths,receipt=labels,weights=meta['checkpoint_sha256']['reader.pt'],
                results=records,torch=str(torch.__version__),
                source={str(p.relative_to(R.ROOT)):A.sha(p) for p in files})


if __name__=='__main__':
    record = audit()
    data = json.dumps(record,indent=2,allow_nan=False)
    target = R.ROOT/'runs/acquisition_sparse_20261214/budget.json'
    if target.is_file():
        assert data==target.read_text()
    else:
        with target.open('x') as f:
            f.write(data)
    for k,v in record['results'].items():
        print(k, {name:value for name,value in v.items() if name!='final'})
