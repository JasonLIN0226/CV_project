"""Per-station subset decisions then a discrete-capacity allocation."""
from itertools import combinations
import json
import numpy as np
import torch

from scripts.aggregate_results import fetch_turn_stations as M
T,C,Cam = M.T,M.C,M.Cam


def local_values(x,y,world,gru):
    vm,vr = [],[]
    for b in range(4):
        col = np.array(list(combinations(range(8),b)),int)
        z = x[:,col].reshape(len(x)*len(col),b)
        act = world(z).argmax(1).reshape(len(x),-1,10)
        h = gru.initial(len(z))
        for item in torch.tensor(z).unbind(1):
            h = gru.step(h,item)
        cmd = gru.logits(gru.unpack(h)).argmax(1).numpy().reshape(len(x),-1,10)
        for a,output in [(act,vm),(cmd,vr)]:
            output.append(np.take_along_axis(y,a,1).sum(2).max(1).reshape(-1,18))
    v,w = np.stack(vm,-1),np.stack(vr,-1)
    return dict(set_model=v,gru=w,either=np.maximum(v,w))


def allocate(value,indices):
    n,b,s = indices.shape
    future = np.zeros((n,b,4),int)
    for j in range(s):
        v = value[np.arange(n)[:,None],indices[:,:,j]]
        updated = np.empty_like(future)
        for k in range(4):
            updated[:,:,k] = (future[:,:,:k+1]+v[:,:,k::-1]).max(2)
        future = updated
    assert (np.diff(future,axis=2)>=0).all()
    return future.mean(1)/(s*10)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    p = T.OUT/"stations.json"
    study = json.loads(p.read_text())
    assert study["source"]==T.sha(M.__file__)
    src = json.loads((T.OUT/"scores_30_10.json").read_text())
    test = T.measurements(T.read("dev"))
    x = test["tokens"].reshape(-1,8)
    y = C.stack_outcomes(T.utility(test,30,10))
    states = M.assignments(len(x)//18)
    data = {s:{} for s in [2,4,8]}
    for seed in T.SEEDS:
        world = C.Frozen(Cam.restore(C.Outcomes,T.WORK/f"world_30_10_{seed}.pt",src["times"][f"model_{seed}"]["sha256"]))
        gru = Cam.restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{seed}.pt",src["times"][f"gru_{seed}"]["sha256"])
        for k,value in local_values(x,y,world,gru).items():
            for s,row in data.items():
                rates = allocate(value,states[:,:,:s])
                if k=="set_model":
                    np.testing.assert_allclose(rates[:,2],study["results"][str(s)]["scores"][f"upper_{seed}"]["families"])
                for b in (2,3):
                    row[f"{k}_{b}_{seed}"] = rates[:,b]
    for s,row in data.items():
        earlier = study["results"][str(s)]["scores"]
        row["codebook"] = np.array(earlier["codebook"]["families"])
        row["uncompressed_gru"] = np.array(src["stats"]["gru"]["families"])
        row["compression_loss"] = row["uncompressed_gru"]-row["codebook"]
        for name in ("set_model","gru","either"):
            for b in (2,3):
                k = f"{name}_{b}"
                row[k] = np.mean([row[f"{k}_{seed}"] for seed in T.SEEDS],0)
                row["lead_"+k] = row["codebook"]-row[k]
            row["free_tags_"+name] = row[name+"_3"]-row[name+"_2"]
        data[s] = {k:T.ci(v) for k,v in row.items()}
        print(s,{k:round(v.mean()*100,2) for k,v in row.items() if k in ["codebook","set_model_2","set_model_3","either_2","either_3","gru_2","gru_3"]})
    with (T.OUT/"address.json").open("x") as f:
        json.dump(dict(results=data,source=T.sha(__file__),plan=T.sha(T.OUT/"address.md"),station=T.sha(p)),f)


if __name__=="__main__":
    main()
