"""One train-only, three-bit filter of observable rotation responses."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_turn as T
from scripts.aggregate_results import fetch_turn_controls as C
from scripts.aggregate_results import fetch_turn_stations as S


OUT = T.OUT
PLAN = OUT/"compact_protocol.md"
FROZEN = OUT/"compact_fit.npz"
FIT = OUT/"compact_fit.json"
GRID = np.array(list(product((-1.,0.,1.),repeat=2)))
MERGES = [(i,j) for i,j in combinations(range(9),2) if np.abs(GRID[i]-GRID[j]).sum()==1]
OPTIONS = list(product(MERGES,(.05,.20),(1,2)))
assert len(OPTIONS)==48


def rotate_target(bank):
    trace = bank["traces"][:,:,:,:16,-1]
    z = trace[...,6]+1j*trace[...,9]
    z[:,1] *= -1j
    mean = np.mean(z/np.abs(z),axis=3)
    assert np.all(np.abs(mean)>1.e-6)
    return np.angle(mean,deg=True).transpose(0,2,1).reshape(-1,2)


def codepoints(pair):
    i,j = pair
    points = GRID.copy()
    points[i] = points[[i,j]].mean(0)
    return np.delete(points,j,axis=0)


def evidence(tokens,types):
    tag = tokens.astype(int)
    face = tag>>7
    label = np.take_along_axis(types,face,axis=1)
    hist = np.bincount((label*128+(tag&127)).ravel(),minlength=384).reshape(3,8,16)+.5
    freq = hist/hist.sum(axis=2,keepdims=True)
    all_bytes = np.arange(256)[:,None]
    f = all_bytes>>7
    index = (GRID.T.astype(int)+1)[f,np.arange(9)]
    return freq[index,(all_bytes>>4)&7,all_bytes&15]


def estimate(tokens,types,likelihood,params):
    merge,alpha,beta = params
    coordinates = codepoints(merge)
    table = np.empty((8,8,256),np.uint8)
    classes = 3*types[:,0]+types[:,1]
    prior = np.bincount(classes,minlength=9)/len(classes)
    state = np.zeros(len(tokens),np.uint8)
    for t,obs in enumerate(tokens.T):
        counts = np.bincount(state.astype(int)*9+classes,minlength=72).reshape(8,9)
        size = counts.sum(1,keepdims=True)
        q = np.where(size>0, counts/np.maximum(size,1),prior)
        q = (1.-alpha)*q+alpha*prior
        weights = q[:,None,:]*likelihood[None,:,:]**beta
        mean = (weights@GRID)/weights.sum(2,keepdims=True)
        errors = np.square(mean[:,:,None,:]-coordinates).sum(-1)
        table[t] = errors.argmin(2)
        state = table[t,state,obs]
    return table,state


def scan(table,x):
    if x.dtype!=np.uint8 or x.ndim!=2 or x.shape[1]!=8:
        raise ValueError("Expected an eight-byte measurement stream")
    path = np.zeros((len(x),9),np.uint8)
    for t in range(8):
        path[:,t+1] = table[t,path[:,t],x[:,t]]
    return path


def fit_model(x,y,fold):
    loss = np.zeros((len(OPTIONS),4))
    for i in range(4):
        tr = fold!=i
        edges = np.quantile(y[tr],[1/3,2/3])
        labels = np.digitize(y,edges)
        like = evidence(x[tr],labels[tr])
        for r,opt in enumerate(OPTIONS):
            table,_ = estimate(x[tr],labels[tr],like,opt)
            code = scan(table,x[~tr])[:,-1]
            pred = codepoints(opt[0])[code]
            loss[r,i] = np.square(pred-(labels[~tr]-1)).mean()
    choice = int(loss.mean(1).argmin())
    edges = np.quantile(y,[1/3,2/3])
    labels = np.digitize(y,edges)
    table,codes = estimate(x,labels,evidence(x,labels),OPTIONS[choice])
    np.testing.assert_array_equal(scan(table,x)[:,-1],codes)
    class_counts = np.stack([np.bincount(3*codes+face,minlength=24).reshape(8,3) for face in labels.T],1)
    prior = class_counts.sum(0)/len(labels)
    if (prior<=0).any():
        raise ValueError("A training response type was never observed")
    post = (class_counts+.5)/(class_counts.sum(2,keepdims=True)+1.5)
    return dict(table=table,ratio=post/prior,edges=edges,codes=codes,types=labels.astype(np.uint8),
                coords=codepoints(OPTIONS[choice][0]),posterior=post,counts=class_counts),choice,loss


def freeze():
    if FROZEN.exists() or FIT.exists():
        raise FileExistsError("Training artifacts already exist")
    begin = perf_counter()
    bank = T.read("train")
    x = T.measurements(bank)["tokens"].reshape(-1,8)
    y = rotate_target(bank)
    n = len(bank["seed"])
    assert n==96 and x.shape==(1728,8)
    arrays,best,loss = fit_model(x,y,np.repeat(np.arange(n)%4,18))
    with FROZEN.open("xb") as f:
        np.savez(f,**arrays)
    deploy = arrays["table"].nbytes+arrays["ratio"].nbytes
    result = dict(protocol=T.sha(PLAN),source=T.sha(__file__),train=T.sha(OUT/"train.json"),
                  frozen=T.sha(FROZEN),measurement=T.sha(T.__file__),seconds=perf_counter()-begin,
                  options=OPTIONS,loss=loss.tolist(),choice=best,params=OPTIONS[best],number_training=len(x),
                  labels=np.bincount(3*arrays["types"][:,0]+arrays["types"][:,1]).tolist(),
                  edges_degrees=arrays["edges"].tolist(),code_counts=arrays["counts"][:,0].sum(1).tolist(),
                  shared_filter_bytes=deploy,folds=4,numpy=np.__version__)
    with FIT.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("Frozen filter",result["params"],result["edges_degrees"],result["code_counts"],result["seconds"])


def update(word,table,t,j,token):
    if word.dtype!=np.uint8 or word.shape[-1]!=3 or token.dtype!=np.uint8:
        raise ValueError("Three bytes of persistent state and one observation byte required")
    if not 0<=t<8 or not 0<=j<8 or token.shape!=word.shape[:-1]:
        raise ValueError("Invalid active station, clock or token shape")
    value = word[...,0].astype(np.uint32)+(word[...,1].astype(np.uint32)<<8)+(word[...,2].astype(np.uint32)<<16)
    prev = (value>>(j*3))&7
    nxt = table[t,prev,token]
    if (nxt>=8).any():
        raise ValueError("State exceeds three bits")
    new = (value & np.uint32(0xffffff ^ (7<<(j*3)))) | (nxt.astype(np.uint32)<<(j*3))
    word[...,0] = new&255
    word[...,1] = (new>>8)&255
    word[...,2] = (new>>16)&255


def decode(word):
    bits = np.unpackbits(word,axis=-1,bitorder="little")
    return (bits.reshape(*word.shape[:-1],8,3)*np.array([1,2,4],np.uint8)).sum(axis=-1,dtype=np.uint8)


def verify_packing(table,x,states):
    n,b,s = states.shape
    assert s==8 and x.shape==(18*n,8)
    word = np.zeros((n,b,3),np.uint8)
    path = scan(table,x)
    rows = 18*np.arange(n)[:,None,None]+states
    for t in range(8):
        for j in range(s):
            update(word,table,t,j,x[rows[:,:,j],t])
            expected = path[rows,t+(np.arange(8)<=j)]
            np.testing.assert_array_equal(decode(word),expected)
    assert word.nbytes==3*n*b
    return word


def weighted(x,z,table,scale,ratio):
    d = np.square((z[:,None,:]-x[None,:,:])/np.asarray(scale)).sum(-1)
    w = np.exp(-.5*(d-d.min(1,keepdims=True)))*ratio
    assert np.isfinite(w).all() and (w.sum(1)>0).all()
    means = np.einsum("ia,aj->ij",w,table.reshape(len(x),-1).astype(float))/w.sum(1,keepdims=True)
    return means.reshape(len(z),*table.shape[1:])


def decide(model,code,train,test,yt,neutral=False):
    geom,query = C.geometry(train),C.geometry(test)
    y = yt.reshape(-1,4,4,2,5)
    n = len(code)
    acts = {k:np.zeros((n,2,5),int) for k in ("committed","corrected")}
    for face in (0,1):
        a,b = geom[:,face],query[:,face]
        labels = model["types"][:,face]
        ratio = model["ratio"][code[:,None],face,labels[None,:]]
        if neutral:
            ratio = np.ones_like(ratio)
        outcomes = y[:,:,:,face]
        prefix = weighted(a,b,outcomes.max(2),1.,ratio).argmax(1)
        acts["committed"][:,face] = weighted(a,b,outcomes.reshape(-1,16,5),1.,ratio).argmax(1)
        for p in range(4):
            rows,goals = np.where(prefix==p)
            if not len(rows):
                continue
            ids,inverse = np.unique(rows,return_inverse=True)
            def measure(d,idx):
                motion = d["first"][:,face].reshape(-1,4,3)[idx,p]
                return np.rint(motion*[2,2,1])/[2,2,1]
            g = np.c_[a,measure(train,slice(None))]
            h = np.c_[b[ids],measure(test,ids)]
            v = weighted(g,h,outcomes[:,p],[1.,1.,1.,1.,2.],ratio[ids])
            acts["corrected"][rows,face,goals] = 4*p+v.argmax(1)[inverse,goals]
        np.testing.assert_array_equal(acts["corrected"][:,face]//4,prefix)
    return {k:v.reshape(n,10) for k,v in acts.items()}


def evaluate():
    start = perf_counter()
    receipt = json.loads(FIT.read_text())
    for key,path in (("protocol",PLAN),("source",__file__),("frozen",FROZEN),("train",OUT/"train.json"),("measurement",T.__file__)):
        assert receipt[key]==T.sha(path)
    with np.load(FROZEN,allow_pickle=False) as f:
        model = dict(f)
    a,b = T.read("train"),T.read("dev")
    assert not np.intersect1d(a["seed"],b["seed"]).size
    train,test = T.measurements(a),T.measurements(b)
    xt,x = train["tokens"].reshape(-1,8),test["tokens"].reshape(-1,8)
    yt,y = (C.stack_outcomes(T.utility(d,30,10)) for d in (train,test))
    np.testing.assert_array_equal(scan(model["table"],xt)[:,-1],model["codes"])
    np.testing.assert_array_equal(np.digitize(rotate_target(a),model["edges"]),model["types"])
    del a,b
    benchmark = json.loads((OUT/"feedback.json").read_text())
    prev = json.loads((OUT/"scores_30_10.json").read_text())
    assert benchmark["controls"]==T.sha(C.__file__) and benchmark["packed"]==T.sha(S.__file__)
    assert benchmark["exact"]==T.sha(OUT/"exact.json")
    ref = benchmark["results"]["8"]
    states = S.assignments(48)
    word = verify_packing(model["table"],x,states)
    final = decode(word)
    code = scan(model["table"],x)[:,-1]
    np.testing.assert_array_equal(final,code[18*np.arange(len(states))[:,None,None]+states])
    acts = decide(model,code,train,test,yt)
    empty = decide(model,code,train,test,yt,True)
    for orig,k in [("recent","committed"),("react","corrected")]:
        np.testing.assert_array_equal(empty[k],prev["logs"][orig]["actions"])
    rate = {k:C.score(y,v).reshape(48,-1).mean(1) for k,v in acts.items()}
    for name in ("original","corrected"):
        keys = []
        for seed in T.SEEDS:
            key = name+"_"+str(seed)
            out = C.score(y,np.array(ref["commands"][key])).reshape(48,-1).mean(1)
            np.testing.assert_allclose(out,ref["stats"][key]["families"])
            keys.append("gru_"+key)
            rate[keys[-1]] = out
        rate["gru_"+name] = np.mean([rate[k] for k in keys],axis=0)
    rate["react"] = C.score(y,empty["corrected"]).reshape(48,-1).mean(1)
    rate["state"] = y.max(1).reshape(48,-1).mean(1)
    np.testing.assert_allclose(rate["state"],prev["stats"]["state"]["families"])
    assert (rate["state"]>=rate["corrected"]).all()
    for k in ("committed","react","gru_original","gru_corrected"):
        rate["corrected_minus_"+k] = rate["corrected"]-rate[k]
    rate["headroom"] = rate["state"]-rate["corrected"]
    rate["margin_to_gate"] = rate["headroom"]-.10
    for k,v in acts.items():
        hits = C.score(y,v).mean(1).reshape(48,18)
        replay = np.take_along_axis(hits[:,None,:],states,axis=2).mean((1,2))
        np.testing.assert_allclose(replay,rate[k])
    sources = [FIT,FROZEN,PLAN,Path(__file__),Path(T.__file__),Path(C.__file__),Path(S.__file__)]
    sources += [OUT/n for n in ("feedback.json","scores_30_10.json","dev.json","train.json")]
    output = dict(sources={str(p.resolve().relative_to(T.ROOT)):T.sha(p) for p in sources},
                  stats={k:T.ci(v) for k,v in rate.items()},commands={k:v.tolist() for k,v in acts.items()},
                  codes=code.tolist(),words=[w.tobytes().hex() for w in word[:,0]],
                  word_count=len(states)*states.shape[1],writes=int(np.prod(states.shape)*8),
                  measurements=len(x)*10,decision_tables=2*len(x)*2,code_counts=np.bincount(code,minlength=8).tolist(),
                  seeds=T.SEEDS,seconds=perf_counter()-start)
    with (OUT/"compact_scores.json").open("x") as f:
        json.dump(output,f,allow_nan=False)
    print({k: [round(100*m["mean"],3),np.round(np.array(m["ci"])*100,3).tolist()] for k,m in output["stats"].items()})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("fit","evaluate"))
    args=p.parse_args()
    if args.phase=="fit":
        freeze()
    else:
        evaluate()
