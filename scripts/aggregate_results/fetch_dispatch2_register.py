"""A ternary state per pending item with dynamically repacked action and score."""
import json
from time import perf_counter
from sklearn.cluster import KMeans
import numpy as np

from scripts.aggregate_results import fetch_dispatch2_waves as W
A,F,M=W.A,W.F,W.M


def dictionary(c,m,centers,kind):
    p=m.transpose(1,0,2)
    d=centers if kind=="sensors" else p[:16,16] if kind=="marginal" else p[:16,:16].reshape(16,-1)
    w=np.bincount(c[:,1].ravel(),minlength=16)
    code=KMeans(3,n_init=10,random_state=17).fit(d,sample_weight=w).labels_
    values=np.stack([np.average(p[:16,:16].mean(-1)[code==i],axis=0,weights=w[code==i]) for i in range(3)])
    return code,values


def register(x,code,values):
    n=len(x)
    word=np.zeros(n,np.uint16)
    for t in range(8):
        word+=(code[x[:,8+t]%16]*3**t).astype(np.uint16)
    last_count,last_score=1,1
    for i,levels in enumerate((4,14,14,64,64,128,128,256)):
        base=3**(8-2*(i//2))
        prev=word.astype(np.int64)
        pending=prev%base
        best=(prev//base)%last_count
        pred=(prev//base//last_count)/max(1,last_score-1) if i else np.full(n,-1.)
        for k in range(2):
            q=values[(pending//(3**k))%3,x[:,i]%16]
            choice=q>pred
            best=np.where(choice,2*i+k,best)
            pred=np.where(choice,q,pred)
        last_count,last_score=2*(i+1),levels
        if i%2:
            pending=pending//9
            base=base//9
        assert base*last_count*last_score<=65536
        packed=pending+base*(best+last_count*np.rint((levels-1)*pred).astype(np.int64))
        assert packed.min()>=0 and packed.max()<65536
        word=packed.astype(np.uint16)
    return word%16


def inspect(a,b,enc,design):
    ca,cb,centers=enc[:3]
    def phys(q):
        v=M.features(q,design[0])
        feasible=q["contact"][...,0]&~q["violation"]
        return (feasible[...,None]&(np.abs(v).max(-1,keepdims=True)<=1.)).astype(float)
    fit,check=phys(a),phys(b)
    x,y=A.assign(check,cb,128,72986)
    m=F.fitmap(ca,fit,centers)
    order=list(range(8,16))+list(range(8))
    z=x[:,order]
    def agg(u):
        return u.reshape(len(cb),-1).mean(1)
    def score(pair):
        return agg(F.decisions(A.forecast(pair,m),y))
    reg=dict(state=agg(y.max(1)),recent=check.mean((1,2,3)),full=score(z))
    v=A.terminal(m)
    for k in (0,1,2,14):
        values=A.backup(v,ca,order) if k==14 else [
            A.backup(v,ca,[0,0,0]+order[t+1:t+k+1])[0] for t in range(2,16)]
        reg["reference" if k==14 else f"look{k}"]=score(A.retain(z,values))
    for name,idx in W.registers(ca,m,x,list(range(8,16)),centers).items():
        reg["binary_"+name]=agg(y[np.arange(len(x)),idx])
    for k in ("sensors","success","marginal"):
        code,values=dictionary(ca,m,centers,k)
        idx=register(x,code,values)
        reg["ternary_"+k]=agg(y[np.arange(len(x)),idx])
    for name,q in A.compression(ca,fit,m,centers,z).items():
        reg["compressed_"+name]=agg(F.decisions(q,y))
    f=M.features(a,design[0])
    metric=dict(centre=-np.abs(F.fitmap(ca,f,centers)).max(-1,keepdims=True),
                mse=-F.fitmap(ca,np.square(f).mean(-1,keepdims=True),centers),
                mae=-F.fitmap(ca,np.abs(f).max(-1,keepdims=True),centers))
    for k,u in metric.items():
        reg[k]=score(A.retain(z,[A.terminal(u)]*14))
    best=max([k for k in reg if k not in ("state","full","reference","look2")],key=lambda k:reg[k].mean())
    reg["lead"]=reg["reference"]-reg[best]
    reg["history"]=reg["full"]-reg["recent"]
    reg["margin"]=reg["reference"]-reg["recent"]-.7*reg["history"]
    print(design,best,[round(reg[k].mean()*100,1) for k in ("recent","full","reference","look1","look2","ternary_success","lead","margin")],flush=True)
    return dict(best=best,design=design,summary={k:F.paired(v) for k,v in reg.items()},
                families={k:v.tolist() for k,v in reg.items()})


def main():
    t=perf_counter()
    q=json.loads((A.OUT/"waves.json").read_text())
    designs=sorted([item for item in q["results"] if item["result"]["order"]=="far"],
                   key=lambda z:-z["result"].get("lead",-1))[:7]
    a,b,enc=W.fitdata()
    results=[inspect(a,b,enc,item["design"]) for item in designs]
    with (A.OUT/"register.json").open("x") as f:
        json.dump(dict(script=F.sha(__file__),plan=F.sha(A.OUT/"register.md"),prior=F.sha(A.OUT/"waves.json"),
                       seconds=perf_counter()-t,results=results),f,allow_nan=False)


if __name__=="__main__":
    main()
