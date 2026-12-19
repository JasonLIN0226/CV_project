"""Compare first-stroke commitments and causal corrections after six control ticks."""
import json
from time import perf_counter
import numpy as np
import torch
from scripts.aggregate_results import fetch_turn_stations as M

T,C = M.T,M.C


def choose(a,b,w,query,train,test,yt,base):
    tr = C.geometry(train)
    dv = C.geometry(test)
    y = yt.reshape(-1,4,4,2,5)
    n = len(b)
    act = {k:np.zeros((n,2,5),int) for k in ["committed","corrected","hybrid","same_prefix"]}
    for f in (0,1):
        r = np.c_[tr[:,f],a]
        h = np.c_[dv[:,f],b]
        scale = [1.,1.,*w]
        table = y[:,:,:,f]
        open_loop = C.knn(r,h,table,scale).reshape(n,16,5).argmax(1)
        prefix = C.knn(r,h,table.max(2),scale).reshape(n,4,5).argmax(1)
        act["committed"][:,f] = open_loop
        for label,initial in [("corrected",prefix),("hybrid",base[:,f]//4),("same_prefix",open_loop//4)]:
            for i in range(4):
                rows,goals = np.where(initial==i)
                ids,inv = np.unique(rows,return_inverse=True)
                if not len(ids):
                    continue
                tr_motion = train["first"][:,f].reshape(-1,4,3)[:,i]
                dv_motion = query(test,f,ids,i)
                round_pose = lambda m:np.rint(m*[2,2,1])/[2,2,1]
                x = np.c_[r,round_pose(tr_motion)]
                z = np.c_[h[ids],round_pose(dv_motion)]
                suffix = C.knn(x,z,table[:,i],[*scale,1.,1.,2.]).reshape(len(ids),4,5).argmax(1)
                act[label][rows,f,goals] = i*4+suffix[inv,goals]
        assert np.array_equal(act["hybrid"][:,f]//4,base[:,f]//4)
        assert np.array_equal(act["same_prefix"][:,f]//4,open_loop//4)
    return {k:v.reshape(n,10) for k,v in act.items()}


def measured(test,face,rows,action):
    return test["first"][:,face].reshape(-1,4,3)[rows,action]


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    started = perf_counter()
    prev = json.loads((T.OUT/"scores_30_10.json").read_text())
    archive = json.loads((T.OUT/"exact.json").read_text())
    train,test = (T.measurements(T.read(k)) for k in ("train","dev"))
    a,b = (x["tokens"].reshape(-1,8) for x in (train,test))
    yt,y = (C.stack_outcomes(T.utility(x,30,10)) for x in (train,test))
    control = choose(np.zeros((len(a),0)),np.zeros((len(b),0)),[],measured,train,test,yt,
                     np.zeros((len(b),2,5),int))
    np.testing.assert_array_equal(control["corrected"],prev["logs"]["react"]["actions"])
    np.testing.assert_array_equal(control["committed"],prev["logs"]["recent"]["actions"])
    results = {}
    for s in (8,4,2):
        oracle = archive["results"][str(s)]
        masks = {}
        logs = {}
        for seed in T.SEEDS:
            gru = M.Cam.restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{seed}.pt",prev["times"][f"gru_{seed}"]["sha256"])
            centers = M.codebook(gru,a,24//s)
            _,fit_codes = M.packed(gru,a,yt,centers,s)
            original,codes = M.packed(gru,b,y,centers,s)
            np.testing.assert_allclose(original,oracle[f"codebook_{seed}"]["families"])
            fit,obs = centers[fit_codes[-1]],centers[codes[-1]]
            base = gru.logits(gru.unpack(torch.tensor(obs))).argmax(1).numpy().reshape(-1,2,5)
            commands = choose(fit,obs,[32,32],measured,train,test,yt,base)
            commands["original"] = base.reshape(-1,10)
            for k,act in commands.items():
                key = f"{k}_{seed}"
                logs[key] = act.tolist()
                masks[key] = C.score(y,act).reshape(48,-1).mean(1)
            np.testing.assert_allclose(masks[f"original_{seed}"],original)
            print(s,seed,{k:round(100*masks[f"{k}_{seed}"].mean(),2) for k in commands},flush=True)
        for k in commands:
            masks[k] = np.mean([masks[f"{k}_{seed}"] for seed in T.SEEDS],0)
        for k,ref in [("corrected","committed"),("hybrid","original"),("same_prefix","committed"),
                      ("corrected","original"),("corrected","same_prefix")]:
            masks[k+"_vs_"+ref] = masks[k]-masks[ref]
        for j in (2,3):
            for k in commands:
                masks[f"upper_{j}_vs_{k}"] = np.array(oracle[f"tick6_{j}"]["families"])-masks[k]
        results[s] = dict(stats={k:T.ci(x) for k,x in masks.items()},commands=logs)
    output = dict(source=T.sha(__file__),plan=T.sha(T.OUT/"feedback.md"),exact=T.sha(T.OUT/"exact.json"),
                  packed=T.sha(M.__file__),controls=T.sha(C.__file__),seconds=perf_counter()-started,results=results)
    with (T.OUT/"feedback.json").open("x") as f:
        json.dump(output,f,allow_nan=False)


if __name__=="__main__":
    main()
