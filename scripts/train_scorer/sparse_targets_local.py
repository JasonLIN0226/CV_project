"""Matched CPU K=4 version of the sparse forecast imitation control."""
import json
from pathlib import Path
import sys
import torch

from scripts.train_scorer import sparse_targets as S
from scripts.train_scorer import acquisition_sparse_local as L

A,R,V = S.A,S.R,S.V


def run(seed,arm):
    torch.set_num_threads(1)
    dest = S.OUT/f"{arm}_{seed}.json"
    weights = dest.with_suffix(".pt")
    if dest.exists() or weights.exists():
        raise FileExistsError(dest)
    fitting = R.guards()
    device = torch.device("cpu")
    actor = A.SEEDS[seed]
    root,base,adapter,meta = R.package(L.WORK,V,seed,device)
    d = {k:v for k,v in A.read_train(root/"train.pt",device).items() if k in S.I.INPUTS}
    b = A.load(root/"bases.pt",device)
    frozen = [p.clone() for m in (base,adapter) for p in m.parameters()]
    y,info = S.targets(d,b,base,adapter)
    stream = R.Z.SparseBatch(d,y,b,base,adapter)
    torch.manual_seed(actor)
    net = R.F.R.Scorer()
    initial = R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))
    if arm=="warm4":
        path = L.CACHE/"weights"/V/str(seed)/"mixed_B0.pt"
        initial = A.sha(path)
        net.load_state_dict(A.load(path,device))
    else:
        assert arm=="cold4"
    prior = json.loads((L.CACHE/f"{arm}_{V}_{seed}.json").read_text())
    sig = prior["signature"].copy()
    assert (sig["initial"],sig["actor"],sig["gpu"],sig["world"],sig["torch"]) == (
        initial,actor,"cpu",meta["checkpoint_sha256"]["reader.pt"],str(torch.__version__))
    assert sig["basis"]==meta["bases"]
    assert all(h==A.sha(R.ROOT/p) for p,h in sig["source"].items())
    for p in (Path(S.__file__),Path(S.I.__file__),Path(__file__),S.OUT/"protocol.md",S.OUT/"local.md"):
        sig["source"][str(p.resolve().relative_to(R.ROOT))] = A.sha(p)
    sig.pop("train")
    log = R.fit(net,stream,actor,4,A.DP.EPOCHS)
    assert all(torch.equal(w,p) and not p.requires_grad for w,p in
               zip(frozen,[p for m in (base,adapter) for p in m.parameters()]))
    assert log["order"]==prior["train"]["order"]
    for k in ["updates","active_decisions","sampled_queries","selector_calls","base_calls"]:
        assert log["counts"][k]==prior["train"]["counts"][k]
    R.F.atomic_save(net.state_dict(),weights)
    fit = dict(signature=sig,train=log,reference=info,job="local",checkpoint=A.sha(weights))
    del stream
    net.load_state_dict(A.load(weights,device))
    fitting[0] = False
    validation,receipt = R.batch(L.WORK,V,"validation",root,base,adapter,device)
    groups = json.loads((root/"groups.json").read_text())
    old = json.loads((S.ARCHIVE/dest.name).read_text())
    assert receipt==old["development"] and groups==old["families"]
    scores = R.evaluate(net,validation)
    R.X.write_json(dest,dict(fit=fit,families=groups,development=receipt,scores=scores))
    print("Complete",dest,flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2])
