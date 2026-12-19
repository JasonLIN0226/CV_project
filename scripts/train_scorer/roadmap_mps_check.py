"""Check native Apple GPU parity for the small PushT selector before any training."""
import json
from pathlib import Path
from math import comb
import platform
import time
import torch
from scripts.train_scorer import optimization_pusht as B


def synthetic(batch, last, mixed):
    torch.manual_seed(17)
    model=B.F.R.Scorer()
    d=dict(p=torch.randn(batch,last+1,128), actions=torch.randn(batch,last+1,2),
           q=torch.arange(batch) % min(last-B.F.FIRST+1,7))
    d['q']=last-d['q']
    costs={t:torch.rand(batch,comb(t-B.F.P.R+1,2)) for t in range(B.F.FIRST,last+1)}
    def solve(device):
        model.to(device)
        net={k:v.to(device) for k,v in d.items()}
        loss={k:v.to(device) for k,v in costs.items()}
        ix=torch.arange(batch,device=device)
        def run():
            model.zero_grad(set_to_none=True)
            risk=B.risk(model,net,loss,ix,mixed,1.)
            risk.mean().backward()
            return risk
        output=run()
        grad=torch.cat([p.grad.flatten() for p in model.parameters()])
        return output.detach().cpu(),grad.cpu(),run
    result=dict(batch=batch,last=last,mixed=mixed)
    if batch<=8:
        loss,grad,_=solve('cpu')
        value,g,_=solve('mps')
        torch.testing.assert_close(loss,value,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(grad,g,atol=2e-6,rtol=2e-4)
        result.update(loss_error=(loss-value).abs().max().item(),
                      gradient_error=(grad-g).abs().max().item())
    else:
        value,g,run=solve('mps')
        assert torch.isfinite(g).all()
        times=[]
        for i in range(3):
            torch.mps.synchronize()
            start=time.perf_counter()
            v=run()
            torch.mps.synchronize()
            times.append(time.perf_counter()-start)
            torch.testing.assert_close(value,v.detach().cpu(),atol=2e-6,rtol=1e-5)
        result.update(seconds=times,allocator_gb=torch.mps.driver_allocated_memory()/1e9)
    print(result,flush=True)
    return result


def main():
    assert torch.backends.mps.is_available()
    records=[synthetic(*x) for x in [(3,12,False),(3,12,True),(4,56,True),(64,56,True)]]
    path=Path('runs/roadmap_20261212/local_reports')
    path.mkdir(exist_ok=True,parents=True)
    (path/'mps_check.json').write_text(json.dumps(dict(kind='synthetic parity and timing only',
        torch=torch.__version__,mac=platform.mac_ver()[0],records=records),indent=2)+'\n')


if __name__=='__main__':
    main()
