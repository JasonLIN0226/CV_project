"""Control policies for the two-face FetchPush decision experiment."""
import json
from itertools import combinations
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.aggregate_results import fetch_turn as T
from scripts.evaluate import physical_fetch_gru as G

OUT, WORK = T.OUT,T.WORK
KEEPS = np.array([[1,2],[0,2],[0,1]])


def stack_outcomes(y):
    n = len(y)
    return y.transpose(0,2,3,1,4).reshape(n*18,16,10)


def score(y,act):
    assert act.shape==(len(y),10) and act.min()>=0 and act.max()<16
    return np.take_along_axis(y,act[:,None,:],1)[:,0]


def knn(a,b,y,scale):
    dist = (((b[:,None]-a[None,:])/np.asarray(scale))**2).sum(-1)
    w = np.exp(-.5*(dist-dist.min(1,keepdims=True)))
    values = np.einsum("ia,aj->ij",w,y.reshape(len(a),-1).astype(float))/w.sum(1,keepdims=True)
    assert np.isfinite(values).all()
    return values


def geometry(m):
    return m["geometry"].repeat(18,axis=0)


def reactive(train,test,yt):
    g,h = geometry(train),geometry(test)
    y = yt.reshape(-1,4,4,2,5)
    n = len(h)
    act = np.empty((n,2,5),dtype=int)
    recent = np.empty_like(act)
    for face in (0,1):
        a,b = g[:,face],h[:,face]
        vals = y[:,:,:,face]
        recent[:,face] = knn(a,b,vals,1.).reshape(n,16,5).argmax(1)
        prefix = knn(a,b,vals.max(2),1.).reshape(n,4,5).argmax(1)
        tr = train["first"][:,face].reshape(-1,4,3)
        dv = test["first"][:,face].reshape(-1,4,3)
        for i in range(4):
            rows,goals = np.where(prefix==i)
            idx,inv = np.unique(rows,return_inverse=True)
            if not len(idx):
                continue
            measurements = lambda x: np.rint(x*np.array([2,2,1]))/np.array([2,2,1])
            features = np.column_stack((a,measurements(tr[:,i])))
            query = np.column_stack((b[idx],measurements(dv[idx,i])))
            pred = knn(features,query,vals[:,i],[1,1,1,1,2]).reshape(len(idx),4,5)
            act[rows,face,goals] = 4*i+pred.argmax(1)[inv,goals]
    return recent.reshape(n,10),act.reshape(n,10)


def compact(train,test,y):
    def counts(x):
        a = np.zeros((len(x),256),float)
        a[np.arange(len(x))[:,None],x] = 1
        return a
    x = counts(train)
    table = []
    for f in range(2):
        z = y[:,:,5*f:5*f+5].reshape(len(x),-1)
        z = z-z.mean(0)
        vec = np.linalg.eigh(np.einsum("ni,nj->ij",z,z))[1][:,-1]
        coeff = np.linalg.solve(np.einsum("ni,nj->ij",x,x)+5*np.eye(256),np.einsum("ni,n->i",x,np.einsum("ni,i->n",z,vec)))
        assert np.isfinite(coeff).all()
        rate = np.max(np.abs(coeff[train].cumsum(1)))
        table.append(np.rint(coeff*120/rate).clip(-127,127).astype(np.int8))
    lookup = np.stack(table,-1)
    def compress(x):
        state = np.zeros((len(x),2),np.int8)
        for incoming in x.T:
            state = np.clip(state.astype(np.int16)+lookup[incoming],-127,127).astype(np.int8)
        return state
    tr,dv = compress(train),compress(test)
    p = knn(tr.astype(float),dv.astype(float),y,11.).reshape(-1,16,10)
    return p.argmax(1),dv,lookup


class Outcomes(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.net = nn.Sequential(nn.Linear(97,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                                 nn.Linear(96,160))

    def forward(self,x,mask):
        ids = torch.stack((x>>4,x&15),-1).long()
        features = torch.cat((F.one_hot(ids,16).flatten(-2).float(),ids.float()/7.5-1),-1)
        enc = self.phi(features)
        n = mask.sum(1,keepdim=True)
        mean = (enc*mask[:,:,None]).sum(1)/n.clamp_min(1)
        mx = enc.masked_fill(~mask[:,:,None],-1e6).amax(1).masked_fill(n==0,0)
        return self.net(torch.cat((mean,mx,n.float()/8),1)).reshape(-1,16,10)


def fit(x,y,seed):
    torch.manual_seed(seed)
    m = Outcomes()
    inputs = torch.tensor(x)
    labels = torch.tensor(y,dtype=torch.float32)
    with torch.no_grad():
        m.net[-1].bias.copy_(torch.logit((labels.sum(0)+.5)/(len(x)+1)).flatten())
    opt = torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.0004)
    sizes = torch.tensor([0,1,2,2,2,3,3,4,5,6,7,8,8,8])
    for _ in range(60):
        for idx in torch.randperm(len(x)).split(64):
            keep = sizes[torch.randint(len(sizes),(len(idx),))]
            mask = torch.rand(len(idx),8).argsort(1)<keep[:,None]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(inputs[idx],mask),labels[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
    return m.eval().requires_grad_(False)


class Frozen:
    def __init__(self,model):
        self.model = model
        self.calls = 0

    @torch.no_grad()
    def __call__(self,mem):
        n,w = mem.shape
        self.calls += n
        x = torch.tensor(mem if w else np.zeros((n,1),dtype=np.uint8))
        mask = torch.full_like(x,w!=0,dtype=torch.bool)
        return torch.cat([self.model(a,b).sigmoid() for a,b in zip(x.split(4096),mask.split(4096))]).numpy()


def projection(model,x,request=False):
    mem = x[:,:2].copy()
    if request:
        mem = mem.repeat(10,axis=0)
        g = np.tile(np.arange(10),len(x))
    rows = np.arange(len(mem))
    for token in x[:,2:].T:
        z = token.repeat(10) if request else token
        pool = np.column_stack((mem,z))
        choices = pool[:,KEEPS]
        best = model(choices.reshape(-1,2)).argmax(1).reshape(-1,3,10)
        value = np.take_along_axis(model(pool),best,axis=1)
        utility = value[rows,:,g] if request else value.mean(2)
        mem = choices[rows,utility.argmax(1)]
    act = model(mem).argmax(1)
    if request:
        return act[rows,g].reshape(-1,10),mem.reshape(-1,10,2)
    return act,mem


def subsets(model,x,y):
    opts = []
    for k in (0,1,2):
        indices = np.array(list(combinations(range(8),k)),int)
        a = model(x[:,indices].reshape(len(x)*len(indices),k)).argmax(1)
        opts.append(np.take_along_axis(y,a.reshape(len(x),-1,10),1))
    outcomes = np.concatenate(opts,1)
    assert outcomes.shape==(len(x),37,10)
    return outcomes.mean(-1).max(1),outcomes.max(1)


def rules(train,x,y):
    yield "first",x[:,:2]
    yield "fifo",x[:,-2:]
    yield "times",x[:,[0,7]]
    rng = np.random.default_rng(1741)
    mem = x[:,:2].copy()
    for t in range(2,8):
        j = rng.integers(0,t+1,len(x)//18).repeat(18)
        rows = np.where(j<2)[0]
        mem[rows,j[rows]] = x[rows,t]
    yield "reservoir",mem
    face = x>>7
    rows = np.arange(len(x))
    def stream(utility):
        mem = np.repeat(x[:,:1],2,axis=1)
        for incoming in x.T:
            axis = incoming>>7
            old = mem[rows,axis]
            keep = (old>>7!=axis) | (utility[incoming]>utility[old])
            chosen = np.where(keep,incoming,old)
            mem[rows,axis] = chosen
        return mem
    last = np.zeros((len(x),2),dtype=np.uint8)
    for incoming in x.T:
        last[rows,incoming>>7] = incoming
    assert np.array_equal(last,np.stack([x[rows,7-np.argmax(face[:,::-1]==f,axis=1)] for f in (0,1)],1))
    yield "face_last",last
    mag = np.where((x&15)==15,0,np.abs((x&15).astype(int)-7))
    rank = np.where(np.arange(256)%16==15,0,abs(np.arange(256)%16-7))
    mem = x[:,:2].copy()
    for incoming in x[:,2:].T:
        pool = np.column_stack((mem,incoming))
        mem = np.take_along_axis(pool,np.argsort(-rank[pool],1,kind="stable")[:,:2],1)
    assert np.array_equal(mem,np.take_along_axis(x,np.argsort(-mag,1,kind="stable")[:,:2],1))
    yield "turn",mem
    best = np.zeros(16)
    for j in range(16):
        count = 0
        for k in range(16):
            mask = (train==16*j+k).any(1)
            best[j] += y[mask].sum(0).max(0).mean()
            count += mask.sum()
        best[j] /= max(1,count)
    for key,values in [("priority",best[x//16]),("turn_face",mag)]:
        expected = np.stack([x[rows,np.where(face==f,values,-1).argmax(1)] for f in (0,1)],1)
        actual = stream(best.repeat(16) if key=="priority" else rank)
        np.testing.assert_array_equal(actual,expected)
        yield key,actual


def evaluate(train,test,mm,deg,save=True):
    x = test["tokens"].reshape(-1,8)
    a = train["tokens"].reshape(-1,8)
    y = stack_outcomes(T.utility(test,mm,deg))
    yt = stack_outcomes(T.utility(train,mm,deg))
    n = len(x)//18
    logs,raw = {},{}
    def add(name,act,mem=None):
        logs[name] = dict(actions=act.tolist(),memory=None if mem is None else mem.tolist())
        raw[name] = score(y,act).reshape(n,-1).mean(1)
    recent,react = reactive(train,test,yt)
    add("recent",recent)
    add("react",react)
    add("prior",np.tile(yt.mean(0).argmax(0),(len(y),1)))
    estimate,state,lut = compact(a,x,yt)
    add("compact",estimate,state)
    logs["compact"]["lookup"] = lut.tolist()
    benchmarks = ["prior","recent","compact","react"]
    raw.update({k:np.array(v["families"]) for k,v in T.physics(T.utility(test,mm,deg)).items()
                if k in ("state","common","late_state")})
    assert (raw["react"]<=raw["late_state"]+1e-12).all()
    times = {}
    for seed in T.SEEDS:
        tag = f"_{seed}"
        models = []
        def observe(module, args):
            if isinstance(module,G.Controller) and not models:
                models.append(module)
        hook = nn.modules.module.register_module_forward_pre_hook(observe)
        try:
            comp = G.fit(a,yt,x,seed)
        finally:
            hook.remove()
        assert len(models)==1
        if save:
            dest = WORK/f"gru_{mm}_{deg}_{seed}.pt"
            with dest.open("xb") as file:
                torch.save(models[0].state_dict(),file)
            comp["sha256"] = T.sha(dest)
        add("gru"+tag,comp.pop("decisions"),comp.pop("state"))
        comp.pop("scores")
        times["gru"+tag] = comp
        start = perf_counter()
        world = fit(a,yt,seed)
        if save:
            dest = WORK/f"world_{mm}_{deg}_{seed}.pt"
            with dest.open("xb") as file:
                torch.save(world.state_dict(),file)
            times["model"+tag] = dict(sha256=T.sha(dest),seconds=perf_counter()-start,
                                     parameters=sum(p.numel() for p in world.parameters()))
        model = Frozen(world)
        start = perf_counter()
        for key,mem in [("full",x),("empty",x[:,:0]),*rules(a,x,yt)]:
            add(key+tag,model(mem).argmax(1),mem)
            if key not in ("full","empty") and key not in benchmarks:
                benchmarks.append(key)
        before = model.calls
        add("project"+tag,*projection(model,x))
        assert model.calls-before==len(x)*25
        add("advance"+tag,*projection(model,x,True))
        upper,strong = subsets(model,x,y)
        raw["subset"+tag] = upper.reshape(n,18).mean(1)
        raw["hindsight"+tag] = strong.reshape(n,-1).mean(1)
        for name in ["project","empty",*benchmarks[4:]]:
            assert (raw[name+tag]<=raw["subset"+tag]+1.e-12).all()
        assert (raw["advance"+tag]<=raw["hindsight"+tag]+1.e-12).all()
        times["scoring"+tag] = dict(seconds=perf_counter()-start,calls=model.calls)
        print(mm,deg,seed,{k:round(v.mean()*100,2) for k,v in raw.items() if k.endswith(tag)},flush=True)
    for name in ["gru","project","full","empty","advance","subset","hindsight",*benchmarks[4:]]:
        raw[name] = np.mean([raw[f"{name}_{s}"] for s in T.SEEDS],0)
    benchmarks += ["gru","empty"]
    top = max(benchmarks,key=lambda k:raw[k].mean())
    recent = max(("recent","prior","empty"),key=lambda k:raw[k].mean())
    for key in ["full","project","advance","gru","compact","subset","hindsight"]:
        for other in ["recent","prior","empty","react","late_state",top]:
            raw[key+"_vs_"+other] = raw[key]-raw[other]
    raw["history"] = raw["full"]-raw[recent]
    raw["recovery_margin"] = raw["project"]-raw[recent]-.7*raw["history"]
    raw["lead"] = raw["project"]-raw[top]
    raw["upper_lead"] = raw["subset"]-raw[top]
    recovery = float((raw["project"]-raw[recent]).mean()/raw["history"].mean())
    return dict(best=top,baseline=recent,recovery=recovery,stats={k:T.ci(v) for k,v in raw.items()},
                logs=logs,times=times,controls=benchmarks)


def run(i):
    torch.set_num_threads(1)
    mm,deg = T.CASES[i]
    outputs = OUT/f"scores_{mm}_{deg}.json"
    if outputs.exists():
        raise FileExistsError(outputs)
    sources = [__file__,T.__file__,G.__file__,OUT/"controls.md",OUT/"physics.json",OUT/"train.json",OUT/"dev.json"]
    digest = {str(T.Path(p).resolve().relative_to(T.ROOT)):T.sha(p) for p in sources}
    assert json.loads((OUT/"physics.json").read_text())["stats"][f"{mm}_{deg}"]["state_gain"]["mean"]>=.15
    train,test = T.read("train"),T.read("dev")
    assert not np.intersect1d(train["seed"],test["seed"]).size
    result = evaluate(T.measurements(train),T.measurements(test),mm,deg)
    with outputs.open("x") as f:
        json.dump(dict(result,source=digest,torch=str(torch.__version__),numpy=np.__version__),f,allow_nan=False)


if __name__=="__main__":
    run(int(sys.argv[1]))
