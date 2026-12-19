"""Train and test an outcome predictor while freezing the eight-station memory codes."""
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.aggregate_results import fetch_turn_compact as K
from scripts.aggregate_results import fetch_turn_decode as D

T,M,C = D.T,D.M,D.C


def network(k):
    return nn.Sequential(nn.Linear(k,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,20))


def inputs(data,code,norm=None):
    q = torch.tensor(np.rint(data["first"]*[2,2,1])/[2,2,1],dtype=torch.float32)
    q = q.transpose(1,2).reshape(-1,2,4,3)
    if norm is None:
        norm = (q.mean((0,1,2)),q.std((0,1,2),unbiased=False).clamp_min(1e-6))
    z = (q-norm[0])/norm[1]
    n = len(q)
    geo = torch.tensor(C.geometry(data),dtype=torch.float32)
    feat = torch.zeros(n,8) if code is None else F.one_hot(torch.tensor(code,dtype=torch.long),8).float()
    first = torch.cat((geo,torch.eye(2).expand(n,-1,-1),feat[:,None].expand(-1,2,-1)),2)
    second = torch.cat((first[:,:,None,:].expand(-1,-1,4,-1),torch.eye(4).expand(n,2,-1,-1),z),3)
    return first,second,norm


def fit(seed,train,code):
    t0 = perf_counter()
    first,second,norm = inputs(train,code)
    y = torch.tensor(T.utility(train,30,10).transpose(0,2,1,3,4),dtype=torch.float32).reshape(-1,2,4,4,5)
    first_y = y.amax(3).reshape(-1,2,20)
    second_y = y.reshape(-1,2,4,20)
    assert len(y)==len(first)==1728
    torch.manual_seed(seed)
    heads = nn.ModuleList([network(12),network(19)])
    digest = lambda: hashlib.sha256(torch.cat([p.detach().flatten() for p in heads.parameters()]).numpy().tobytes()).hexdigest()
    initial = digest()
    gen = torch.Generator().manual_seed(780+seed)
    opt = torch.optim.AdamW(heads.parameters(),lr=.003,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.0003)
    order = []
    for _ in range(60):
        batch = torch.randperm(len(y),generator=gen)
        order.append(batch)
        for r in batch.split(64):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(heads[0](first[r]),first_y[r])
            loss = loss+F.binary_cross_entropy_with_logits(heads[1](second[r]),second_y[r])
            loss.backward()
            nn.utils.clip_grad_norm_(heads.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        scheduler.step()
    receipt = dict(order=hashlib.sha256(torch.stack(order).numpy().tobytes()).hexdigest(),initial=initial,
                   final=digest(),parameters=sum(p.numel() for p in heads.parameters()),seconds=perf_counter()-t0)
    return heads.eval().requires_grad_(False),norm,receipt


@torch.no_grad()
def deploy(heads,observed,code,norm):
    first,second,_ = inputs(observed,code,norm)
    n = len(first)
    prefix = heads[0](first).reshape(n,2,4,5).argmax(2)
    row,face,goal = torch.meshgrid(torch.arange(n),torch.arange(2),torch.arange(5),indexing="ij")
    actual = second[row,face,prefix]
    logits = heads[1](actual).reshape(n,2,5,4,5)
    suffix = logits[row,face,goal,:,goal].argmax(-1)
    assert suffix.shape==prefix.shape
    return (4*prefix+suffix).reshape(n,10).numpy()


def hybrid(y,motion,z,act):
    successes = 0
    for g in range(10):
        first = act[:,g]//4
        for c in np.unique(z):
            rows = np.flatnonzero(z==c)
            assert len(np.unique(first[rows]))==1
            i = first[rows[0]]
            _,ids = np.unique(motion[g//5,rows,i],axis=0,return_inverse=True)
            for j in np.unique(ids):
                r = rows[ids.ravel()==j]
                assert len(np.unique(act[r,g]))==1
                successes += y[r,i,:,g].sum(0).max()
    return successes/180


def report(act,codes,test,optimal):
    table = C.stack_outcomes(T.utility(test,30,10))
    y = table.reshape(-1,18,4,4,10)
    actual = C.score(table,act).reshape(48,-1).mean(1)
    prefix = []
    for i,z in enumerate(codes.reshape(48,18)):
        motion = np.rint(test["first"][i]*[2,2,1]).astype(int)
        prefix.append(hybrid(y[i],motion,z,act[18*i:18*(i+1)]))
    prefix = np.asarray(prefix)
    assert np.all((actual<=prefix+1e-10)&(prefix<=optimal+1e-10))
    return dict(rate=actual,first_loss=optimal-prefix,suffix_loss=prefix-actual)


def main():
    torch.set_num_threads(1)
    started = perf_counter()
    dest = T.OUT/"decision.json"
    if dest.exists():
        raise FileExistsError(dest)
    sources = [T.OUT/x for x in ("compact_fit.npz","decoding.json","feedback.json","compact_scores.json",
                                "scores_30_10.json","decision_model_plan.md","dev.json","train.json")]
    frozen = dict(np.load(sources[0],allow_pickle=False))
    decode,feedback,filter_scores,prior = (json.loads(p.read_text()) for p in sources[1:5])
    assert decode["source"]==T.sha(D.__file__)
    train = T.measurements(T.read("train"))
    x = train["tokens"].reshape(-1,8)
    codes = K.scan(frozen["table"],x)[:,-1]
    np.testing.assert_array_equal(codes,frozen["codes"])
    nets = {}
    for seed in T.SEEDS:
        gru = M.Cam.restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{seed}.pt",prior["times"][f"gru_{seed}"]["sha256"])
        centers = M.codebook(gru,x,3)
        z = M.packed(gru,x,C.stack_outcomes(T.utility(train,30,10)),centers,8)[1][-1]
        for name,code in (("empty",None),("filter",codes),("gru",z)):
            key = f"{name}_{seed}"
            model,norm,receipt = fit(seed,train,code)
            save = T.WORK/(key+"_decision.pt")
            if save.exists():
                raise FileExistsError(save)
            torch.save(dict(model=model.state_dict(),norm=norm),save)
            receipt["sha256"] = T.sha(save)
            nets[key] = model,norm,receipt
            print(key,receipt["seconds"],flush=True)
            for field in ("initial","order"):
                assert receipt[field]==nets[f"empty_{seed}"][2][field]
    test = T.measurements(T.read("dev"))
    scores,commands = {},{}
    for key,(model,norm,receipt) in nets.items():
        kind = key.split("_")[0]
        ref = key if kind=="gru" else kind
        z = np.array(decode["codes"][ref])
        optimum = np.array(decode["stats"][ref]["ideal"]["families"])
        t = perf_counter()
        act = deploy(model,test,None if kind=="empty" else z,norm)
        receipt["inference_seconds"] = perf_counter()-t
        commands[key] = act.tolist()
        if kind=="gru":
            old = feedback["results"]["8"]["commands"][key.replace("gru","corrected")]
        elif kind=="filter":
            old = filter_scores["commands"]["corrected"]
        else:
            old = prior["logs"]["react"]["actions"]
        a = report(act,z,test,optimum)
        b = report(np.array(old),z,test,optimum)
        np.testing.assert_allclose(b["rate"],decode["stats"][ref]["score"]["families"])
        scores[key] = {**a,**{"prior_"+k:v for k,v in b.items()}}
    for kind in ("empty","filter","gru"):
        scores[kind] = {k:np.mean([scores[f"{kind}_{seed}"][k] for seed in T.SEEDS],0) for k in a.keys()|{"prior_"+n for n in b}}
    stats = {}
    for key,c in scores.items():
        empty = key.replace("filter","empty").replace("gru","empty")
        c.update(delta=c["rate"]-c["prior_rate"],vs_empty=c["rate"]-scores[empty]["rate"],
                 headroom=np.array(prior["stats"]["state"]["families"])-c["rate"])
        stats[key] = {k:T.ci(v) for k,v in sorted(c.items())}
        if key in ("empty","gru","filter"):
            print(key,{k:np.round(100*np.array([v["mean"],*v["ci"]]),3).tolist() for k,v in stats[key].items()})
    data = dict(stats=stats,commands=commands,sources={p.name:T.sha(p) for p in sources},source=T.sha(__file__),
                receipts={k:v[2] for k,v in nets.items()},seconds=perf_counter()-started)
    with dest.open("x") as f:
        json.dump(data,f,allow_nan=False)


if __name__=="__main__":
    main()
