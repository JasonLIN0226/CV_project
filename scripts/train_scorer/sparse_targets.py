"""Fit the previously missing sampled imitation arm on v5c."""
import argparse
import json
import os
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_sparse_run as R
from scripts.train_scorer import acquisition_pusht_imitation as I

A = R.A
V = "v5c"
OUT = R.ROOT/"runs/sparse_targets_20261214"
ARCHIVE = R.ROOT/"runs/acquisition_sparse_20261214"/V


@torch.no_grad()
def targets(d,b,base,adapter):
    assert set(d)==I.INPUTS
    q = d["q"]
    start = A.timer(q.device)
    projected = d["p"].new_zeros(len(q),int(q.max())+1,len(A.HORIZONS),A.RANK)
    norms = projected.new_zeros(projected.shape[:-1])
    count,checks,worst = 0,0,0.
    for t in range(R.F.FIRST,int(q.max())+1):
        active = (q>=t).nonzero().flatten()
        batch = dict(q=torch.full_like(active,t),p=d["p"][active,:t+1],
                     actions=d["actions"][active,:t+max(A.HORIZONS)])
        full = I.reference(batch,base,adapter)
        y = full@b["gram"]
        norm = (y*full).sum(-1)
        projected[active,t] = y
        norms[active,t] = norm
        count += len(active)
        if t in {R.F.FIRST, (R.F.FIRST+int(q.max()))//2,int(q.max())}:
            rows = torch.arange(min(12,len(active)),device=q.device)
            time = batch["q"][rows]
            ctx = A.context(batch,rows,time)
            pair = A.slot_indices(time,"fifo")[0]
            valid = torch.ones_like(pair,dtype=torch.bool)
            pair_coeff = base(ctx)+adapter(ctx,A.slots(batch,rows,time,pair,valid),valid)
            error = A.mse(pair_coeff,y[rows],norm[rows],b)
            direct = ((pair_coeff-full[rows])@b["basis"].T).square().mean(-1)
            torch.testing.assert_close(error,direct,atol=5e-5,rtol=1e-5)
            checks += len(rows)
            worst = max(worst,float((error-direct).abs().max()))
    assert count==int((q-R.F.FIRST+1).sum())
    return dict(y=projected,squared=norms),dict(full_calls=count,extra_pairs=checks,
                                             check_max=worst,seconds=A.timer(q.device)-start)


def run(work,seed,arm):
    dest = OUT/f"{arm}_{seed}.json"
    weights = OUT/f"{arm}_{seed}.pt"
    if dest.exists() or weights.exists():
        raise FileExistsError(dest)
    fitting = R.guards()
    device = torch.device("cuda")
    actor = A.SEEDS[seed]
    root,base,adapter,meta = R.package(work,V,seed,device)
    d = {k:v for k,v in A.read_train(root/"train.pt",device).items() if k in I.INPUTS}
    b = A.load(root/"bases.pt",device)
    frozen = [p.clone() for m in (base,adapter) for p in m.parameters()]
    y,info = targets(d,b,base,adapter)
    stream = R.Z.SparseBatch(d,y,b,base,adapter)
    torch.manual_seed(actor)
    net = R.F.R.Scorer().to(device)
    if arm=="mixed16":
        init = work/R.CROSS/V/f"reader_{seed}"/"mixed_B0.pt"
        initial = A.sha(init)
        net.load_state_dict(A.load(init,device))
    else:
        initial = R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))
    files = [Path(m.__file__) for m in [R,R.Z,A,A.DP,R.X,R.X.B,R.T,R.X.P,R.F,R.F.R,R.X.W,I]]
    files.extend([Path(__file__),OUT/"protocol.md"])
    stamp = dict(seed=seed,actor=actor,version=V,arm=arm,initial=initial,
                 world=meta["checkpoint_sha256"]["reader.pt"],basis=meta["bases"],
                 source={str(p.resolve().relative_to(R.ROOT)):A.sha(p) for p in files},
                 gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    assert "H200" in stamp["gpu"]
    log = R.fit(net,stream,actor,16,A.DP.EPOCHS)
    assert all(torch.equal(w,p) and not p.requires_grad for w,p in
               zip(frozen,[p for m in (base,adapter) for p in m.parameters()]))
    R.F.atomic_save(net.state_dict(),weights)
    fit = dict(signature=stamp,train=log,reference=info,job=os.environ["SLURM_JOB_ID"],
               checkpoint=A.sha(weights))
    del stream
    net.load_state_dict(A.load(weights,device))
    fitting[0] = False
    prior = json.loads((ARCHIVE/dest.name).read_text())
    sig = prior["fit"]["signature"]
    for key in stamp.keys()-{"source"}:
        assert stamp[key]==sig[key],key
    assert all(stamp["source"].get(s)==v for s,v in sig["source"].items() if not s.endswith(".md"))
    earlier = prior["fit"]["train"]
    assert log["order"]==earlier["order"]
    for k in ["updates","active_decisions","sampled_queries","selector_calls","base_calls"]:
        assert log["counts"][k]==earlier["counts"][k]
    validation,receipt = R.batch(work,V,"validation",root,base,adapter,device)
    groups = json.loads((root/"groups.json").read_text())
    assert receipt==prior["development"] and groups==prior["families"]
    scores = R.evaluate(net,validation)
    R.X.write_json(dest,dict(fit=fit,families=groups,development=receipt,scores=scores))
    print("Complete",dest)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("seed",type=int,choices=[17,29,43])
    p.add_argument("arm",choices=["mixed16","cold16"])
    opts = p.parse_args()
    run(opts.work,opts.seed,opts.arm)
