"""Exact finite distribution audit for independent-station memory allocation."""
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from scripts.aggregate_results import fetch_turn as T
from scripts.aggregate_results import fetch_turn_controls as C
from scripts.aggregate_results import fetch_turn_stations as S

STATIONS = (2,4,8)
NAMES = ("set_model","gru","either","gru_order","either_order","request_choice","fixed_empty")
OUT = T.OUT


def local_counts(x,y,world,gru):
    """Best number of hits on ten requests, using a common subset at each size."""
    counts = {key:[] for key in NAMES}
    totals = []
    for k in range(4):
        subsets = np.array(list(combinations(range(8),k)),int)
        n = len(x)
        m = len(subsets)
        orders = list(permutations(range(k)))
        votes = np.zeros((n,m,10),bool)
        best_r = np.zeros((n,m),np.int64)
        best_s = np.zeros_like(best_r)
        changed = 0
        for p,order in enumerate(orders):
            inp = x[:,subsets[:,list(order)]].reshape(n*m,k)
            chosen_s = world(inp).argmax(axis=1).reshape(n,m,10)
            hidden = gru.initial(len(inp))
            for tok in torch.tensor(inp).T:
                hidden = gru.step(hidden,tok)
            chosen_r = gru.logits(gru.unpack(hidden)).argmax(1).numpy().reshape(n,m,10)
            ss = np.take_along_axis(y,chosen_s,axis=1)
            rr = np.take_along_axis(y,chosen_r,axis=1)
            votes |= ss|rr
            best_s = np.maximum(best_s,ss.sum(-1))
            best_r = np.maximum(best_r,rr.sum(-1))
            if p==0:
                native_s, native_r = best_s.max(1),best_r.max(1)
                first = chosen_s.copy()
            else:
                changed += int((chosen_s!=first).sum())
        values = (native_s,native_r,np.maximum(native_s,native_r),
                  best_r.max(1),np.maximum(best_r,best_s).max(1),votes.sum(2).max(1),votes.sum(2).max(1) if k else native_s)
        for name,val in zip(NAMES,values):
            counts[name].append(val.reshape(-1,18))
        totals.append(dict(k=k,subsets=m,orders=len(orders),decisions_per_model=n*m*len(orders)*10,
                           set_order_changed=changed))
    tables = {name:np.stack(vals,axis=-1) for name,vals in counts.items()}
    for a,b in (("gru","gru_order"),("either","either_order"),("either_order","request_choice")):
        assert (tables[a]<=tables[b]).all()
    return tables,totals


def exact(table):
    """Integer multiplicities of max-plus capacity vectors, net of empty return."""
    assert table.shape==(18,4) and table.min()>=0 and table.max()<=10
    d = np.maximum.accumulate(table-table[:,:1],axis=1)
    scores = np.zeros((1,4),np.int64)
    counts = np.ones(1,np.int64)
    totals = {}
    peak = 0
    for s in range(1,9):
        new = np.zeros((len(scores),18,4),np.int64)
        for k in range(1,4):
            new[:,:,k] = (scores[:,None,:k+1]+d[None,:,k::-1]).max(axis=2)
        assert (np.diff(new,axis=-1)>=0).all() and new.max()<=30
        code = new[:,:,1]*31**2+new[:,:,2]*31+new[:,:,3]
        keys,ids = np.unique(code.ravel(),return_inverse=True)
        masses = np.zeros(len(keys),np.int64)
        np.add.at(masses,ids.ravel(),np.repeat(counts,18))
        counts = masses
        assert counts.sum()==18**s and counts.min()>0
        scores = np.stack((keys*0,keys//961,(keys//31)%31,keys%31),1)
        peak = max(peak,len(keys))
        if s in STATIONS:
            base = s*(18**(s-1))*table[:,0].sum()
            totals[s] = base+counts@scores
            assert totals[s][-1]<=10*s*(18**s)
    return totals,peak


def enumerate_allocations(local):
    """Independent enumeration on vectors of particular joint assignments."""
    s = local.shape[-2]
    base = local[...,0].sum(-1)
    vals = [base]
    diff = local-local[...,:1]
    for k in range(1,4):
        hi = vals[-1].copy()
        for allocation in combinations_with_replacement(range(s),k):
            gain = sum(diff[...,station,allocation.count(station)] for station in set(allocation))
            hi = np.maximum(hi,base+gain)
        vals.append(hi)
    return np.stack(vals,axis=-1)


def sampled(table,states):
    n = len(table)
    local = table[np.arange(n)[:,None,None],states]
    return enumerate_allocations(local).mean(axis=1)/(10*states.shape[2])


def check_small(table,totals):
    for s in [2,4]:
        ids = np.indices((18,)*s).reshape(s,-1).T
        check = table if s==2 else table[:1]
        direct = enumerate_allocations(check[:,ids]).sum(axis=1)
        np.testing.assert_array_equal(direct,totals[s][:len(check)])


def matched_control(gru,tr,x,y,s):
    """Rebuild the original shared centers and decode indices at every step."""
    centers = S.codebook(gru,tr,24//s)
    assert len(centers)<=2**(24//s)
    tree = cKDTree(centers)
    code = None
    for tokens in x.T:
        start = gru.initial(len(x)) if code is None else torch.tensor(centers[code])
        state = gru.step(start,torch.tensor(tokens)).numpy()
        dist,code = tree.query(state,workers=1)
        np.testing.assert_allclose(np.linalg.norm(centers[code].astype(float)-state,axis=-1),dist)
    action = gru.logits(gru.unpack(torch.tensor(centers[code]))).argmax(1).numpy()
    return y[np.arange(len(y))[:,None],action,np.arange(10)].reshape(-1,18,10).mean((1,2))


def ci(arr,draws):
    bounds = np.quantile(arr[draws].mean(1),[.025,.975])
    return dict(mean=float(arr.mean()),ci=bounds.tolist(),families=arr.tolist())


def reconstruct():
    start = perf_counter()
    torch.set_num_threads(1)
    study = json.loads((OUT/"stations.json").read_text())
    addr = json.loads((OUT/"address.json").read_text())
    fit = json.loads((OUT/"scores_30_10.json").read_text())
    assert study["source"]==T.sha(S.__file__)
    assert study["plan"]==T.sha(OUT/"stations.md")
    assert study["original"]==T.sha(OUT/"scores_30_10.json")
    assert addr["station"]==T.sha(OUT/"stations.json")
    assert addr["plan"]==T.sha(OUT/"address.md")
    assert addr["source"]==T.sha(Path(__file__).with_name("fetch_turn_address.py"))
    train = T.measurements(T.read("train"))
    dev = T.measurements(T.read("dev"))
    x = dev["tokens"].reshape(-1,8)
    tr = train["tokens"].reshape(-1,8)
    y = C.stack_outcomes(T.utility(dev,30,10))
    n = len(x)//18
    assert n==48
    states = S.assignments(n)
    draws = np.random.default_rng(191223).integers(n,size=(20_000,n))
    audit = dict(sha={},counts={},peak_states=0,checked_family_rates=0,max_sample_discrepancy=0.,
                 archive_path="address.json",capacities=[2,3],stations=list(STATIONS),seeds=list(T.SEEDS),
                 bootstrap=dict(seed=191223,unit="fixture",draws=len(draws)),numpy=np.__version__,torch=str(torch.__version__))
    paths = [Path(__file__),Path(C.__file__),Path(T.__file__),Path(S.__file__),Path(C.G.__file__)]
    paths += [OUT/name for name in ["stations.json","address.json","scores_30_10.json","train.json","dev.json"]]
    audit["sha"] = {str(p.resolve().relative_to(T.ROOT)):T.sha(p) for p in paths}
    raw = {s:{} for s in STATIONS}
    for seed in T.SEEDS:
        def load(name,m):
            path = T.WORK/f"{name}_30_10_{seed}.pt"
            tag = "model" if name=="world" else name
            digest = T.sha(path)
            assert fit["times"][f"{tag}_{seed}"]["sha256"]==digest
            audit["sha"][str(path.relative_to(T.ROOT))] = digest
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            return m.eval().requires_grad_(False)
        world = C.Frozen(load("world",C.Outcomes()))
        gru = load("gru",C.G.Controller(10))
        tables,audit["counts"][seed] = local_counts(x,y,world,gru)
        for s in STATIONS:
            r = matched_control(gru,tr,x,y,s)
            np.testing.assert_allclose(r,study["results"][str(s)]["scores"][f"codebook_{seed}"]["families"],atol=1e-13,rtol=0)
            raw[s][f"codebook_{seed}"] = r
        for name,table in tables.items():
            results = []
            for t in table:
                totals,peak = exact(t)
                results.append(totals)
                audit["peak_states"] = max(audit["peak_states"],peak)
            nums = {s:np.stack([v[s] for v in results]) for s in STATIONS}
            check_small(table,nums)
            for s in STATIONS:
                values = nums[s]/(10*s*18**s)
                if name in ("set_model","gru","either"):
                    old = sampled(table,states[:,:,:s])
                for b in (2,3):
                    key = f"{name}_{b}_{seed}"
                    raw[s][key] = values[:,b]
                    if name in ("set_model","gru","either"):
                        ref = np.array(addr["results"][str(s)][key]["families"])
                        delta = float(np.max(np.abs(old[:,b]-ref)))
                        assert delta<1e-13
                        audit["max_sample_discrepancy"] = max(audit["max_sample_discrepancy"],delta)
                        audit["checked_family_rates"] += n
                        raw[s]["exact_minus_sampled_"+key] = values[:,b]-ref
        print("Verified",seed,"elapsed",round(perf_counter()-start,1),flush=True)
    bounds, caps = universal(y.reshape(-1,18,16,10))
    with_feedback, caps_late = universal(y.reshape(-1,18,4,4,10).any(axis=3))
    for s in STATIONS:
        assert (bounds[s]<=with_feedback[s]+1e-14).all()
    pair, pair_check = station_locality(y)
    audit["fallback_checks"] = validate_fallbacks(y)
    audit["pair_relaxation"] = pair_check
    audit["capped_misses"] = caps.tolist()
    audit["capped_misses_late"] = caps_late.tolist()
    audit["results"] = {}
    for s,metric in raw.items():
        avg = {}
        for k in metric:
            name = k.rsplit("_",1)[0]
            if name not in avg:
                avg[name] = np.mean([metric[f"{name}_{seed}"] for seed in T.SEEDS],axis=0)
        metric.update(avg)
        ref = study["results"][str(s)]["scores"]
        history = np.array(ref["full"]["families"])-np.array(ref["recent"]["families"])
        for name in NAMES:
            for b in (2,3):
                key = f"{name}_{b}"
                metric[f"minus_codebook_{key}"] = metric[key]-metric["codebook"]
                metric[f"recovery_margin_{key}"] = metric[key]-np.array(ref["recent"]["families"])-.7*history
            metric[f"extra_slot_{name}"] = metric[f"{name}_3"]-metric[f"{name}_2"]
        for b in (2,3):
            ceiling = bounds[s][:,b-2]
            state = np.asarray(json.loads((OUT/"physics.json").read_text())["stats"]["30_10"]["state"]["families"])
            for seed in T.SEEDS:
                for k in ("set_model","gru","gru_order","fixed_empty"):
                    assert (metric[f"{k}_{b}_{seed}"]<=ceiling+1e-14).all()
                assert (metric[f"fixed_empty_{b}_{seed}"]<=metric[f"request_choice_{b}_{seed}"]+1e-14).all()
            assert (ceiling<=state+1e-14).all()
            metric[f"station_local_{b}"] = ceiling
            metric[f"local_lead_{b}"] = ceiling-metric["codebook"]
            metric[f"tick6_{b}"] = with_feedback[s][:,b-2]
            metric[f"tick6_lead_{b}"] = metric[f"tick6_{b}"]-metric["codebook"]
            metric[f"pair_relaxation_{b}"] = pair[s][:,b-2]
            metric[f"order_gain_{b}"] = metric[f"gru_order_{b}"]-metric[f"gru_{b}"]
            metric[f"post_request_gain_{b}"] = metric[f"request_choice_{b}"]-metric[f"either_order_{b}"]
        audit["results"][s] = {k:ci(v,draws) for k,v in metric.items()}
    audit["sha"]["runs/fetch_turn_20261214/physics.json"] = T.sha(OUT/"physics.json")
    audit["seconds"] = perf_counter()-start
    return audit


def tails(frontier,s):
    """Expected residuals scaled by 18**s for all undominated fallback combinations."""
    choices = list(combinations_with_replacement(range(len(frontier)),s))
    p = np.array(frontier)[np.array(choices)]
    masses = np.ones((len(p),2,1),np.int64)
    for q in p.transpose(1,0,2):
        nxt = np.zeros((*q.shape,masses.shape[-1]+1),np.int64)
        nxt[:,:,:-1] += masses*(18-q[:,:,None])
        nxt[:,:,1:] += masses*q[:,:,None]
        masses = nxt
    assert (masses.sum(axis=-1)==18**s).all()
    return np.stack([(masses.sum(1)@np.maximum(0,np.arange(s+1)-b)).min() for b in (2,3)])


def station_locality(y):
    """Relax the shared allocation to one per pair of requests and optimize all fallbacks."""
    from functools import lru_cache
    tail = lru_cache(None)(tails)
    labels = y.reshape(-1,18,16,10)
    loss = (labels.max(axis=2,keepdims=True)&~labels).astype(np.int64)
    n = len(labels)
    costs = {}
    size = []
    for i,j in combinations(range(10),2):
        missed = loss[:,:,:,i,None]+loss[:,:,None,:,j]
        ever = (missed>=1).sum(1).reshape(n,-1)
        both = (missed>=2).sum(1).reshape(n,-1)
        rows = []
        for a,b in zip(ever,both):
            opt = np.full(19,19)
            np.minimum.at(opt,a,b)
            front = np.flatnonzero(np.diff(np.r_[19,np.minimum.accumulate(opt)])<0)
            candidates = tuple((int(k),int(opt[k])) for k in front)
            size.append(len(candidates))
            rows.append([tail(candidates,s) for s in STATIONS])
        costs[(i,j)] = np.array(rows)
    @lru_cache(None)
    def match(ids):
        if len(ids)==2:
            return costs[ids]
        return np.maximum.reduce([costs[ids[0],ids[k]]+match(ids[1:k]+ids[k+1:]) for k in range(1,len(ids))])
    failures = match(tuple(range(10)))
    wins = labels.any(2).sum((1,2))
    ceilings = {}
    for j,s in enumerate(STATIONS):
        num = wins[:,None]*s*18**(s-1)-failures[:,j]
        ceilings[s] = num/(10*s*18**s)
        assert (np.diff(num,axis=1)>=0).all()
    return ceilings,dict(maximum_frontier=max(size),pair_subproblems=len(size),unique_tables=tail.cache_info().currsize)


def truncate(loss):
    """For each cap t, minimize total capped misses over all fallback action maps."""
    n,_,g = loss.shape
    ids = np.arange(1<<n)
    size = np.array([i.bit_count() for i in ids],np.uint8)
    masks = (loss*(1<<np.arange(n))[:,None,None]).sum(axis=0)
    cost = np.zeros(len(ids),np.int16)
    for actions in masks.T:
        choices = np.unique(actions)
        superset = (choices[:,None]&choices[None,:])==choices[None,:]
        options = choices[superset.sum(axis=1)==1]
        best = size[ids & options[0]]
        for mask in options[1:]:
            best = np.minimum(best,size[ids & mask])
        cost += best
    envelope = np.full(n+1,n*g+1)
    np.minimum.at(envelope,n-size,cost)
    h = (envelope[None,:]+np.outer(np.arange(g+1),np.arange(n+1))).min(axis=1)
    diff = np.diff(h)
    assert h[0]==0 and h[-1]==loss.sum(0).min(0).sum()
    assert (np.diff(diff)<=0).all() and diff.min()>=0 and diff.max()<=n
    return h


def universal(labels):
    from math import comb
    loss = (labels.max(axis=2,keepdims=True)&~labels).astype(np.int64)
    h = np.stack([truncate(misses) for misses in loss])
    q = np.diff(h,axis=1)
    wins = labels.any(2).sum((1,2))
    bounds = {}
    for s in STATIONS:
        num = []
        for b in (2,3):
            residual = np.zeros_like(q)
            for j in range(b+1,s+1):
                residual += (j-b)*comb(s,j)*q**j*(18-q)**(s-j)
            num.append(wins*s*18**(s-1)-residual.sum(1))
        bounds[s] = np.stack(num,axis=1)/(s*10*18**s)
    return bounds, h


def validate_fallbacks(y):
    """Brute-force distinct station action maps and response-dependent allocation."""
    from math import comb
    rng = np.random.default_rng(38164)
    n,s,g = 4,4,3
    maps = np.array(list(product(range(2),repeat=g)))
    assignments = np.array(list(product(range(len(maps)),repeat=s)))
    joint = np.array(list(product(range(n),repeat=s)))
    for _ in range(12):
        table = rng.integers(0,2,(n,2,g)).astype(bool)
        loss = (table.max(1,keepdims=True)&~table).astype(np.int64)
        L = loss[:,maps,np.arange(g)].sum(-1)
        h = truncate(loss)
        cap = np.minimum(L[:,:,None],np.arange(g+1)).sum(0).min(0)
        np.testing.assert_array_equal(h,cap)
        aggregate = np.sort(L[joint[None,:,:],assignments[:,None,:]],axis=-1)
        for b in [2,3]:
            direct = aggregate[:,:,:s-b].sum((1,2)).min()
            residual = sum((j-b)*comb(s,j)*q**j*(n-q)**(s-j)
                           for q in np.diff(h) for j in range(b+1,s+1))
            assert direct>=residual
    labels = y.reshape(-1,18,16,10)
    loss = (labels.max(axis=2,keepdims=True)&~labels).astype(np.int64)
    checks = 0
    for item in loss:
        for i,j in combinations(range(10),2):
            missed = item[:,:,i,None]+item[:,None,:,j]
            h = [np.minimum(missed,k).sum(0).min() for k in range(3)]
            np.testing.assert_array_equal(h,truncate_two(item[:,:,[i,j]]))
            checks+=1
    return dict(synthetic_tables=12,action_maps=len(assignments),joint_cases=len(joint),
                budgets=[2,3],physical_request_pairs=checks)


def truncate_two(loss):
    """Check clipped two-request costs via per-world deletion of excess misses."""
    first = np.packbits(loss[:, :, 0].T,axis=-1,bitorder="little")
    last = np.packbits(loss[:, :, 1].T,axis=-1,bitorder="little")
    either = np.bitwise_or(first[:,None,:],last[None,:,:])
    return [0,np.unpackbits(either,axis=-1).sum(-1).min(),loss.sum(0).min(0).sum()]


def render(audit):
    res = audit["results"]
    def fmt(s,k,ci=False):
        d = res[s][k]
        number = f"{100*d['mean']:.2f}"
        if ci:
            number += " ["+", ".join(f"{100*x:.2f}" for x in d["ci"])+"]"
        return number
    peak, original = audit["peak_states"],audit["checked_family_rates"]
    maxdelta = max(abs(row["mean"]) for v in res.values() for k,row in v.items()
                   if k.startswith("exact_minus_sampled_") and k.split("_")[-1] in ("2","3"))
    changes = sum(t["set_order_changed"] for rows in audit["counts"].values() for t in rows)
    lines = [
        "# How far can records about individual packages go?",
        "",
        "**Under a late uniform request and a committed push, a station-local memory that serves at most three packages cannot meet the ten-point criterion in this development bank.** This remains true if any package with a record gets perfect control and each package without one uses its best possible response to being skipped. Eight packages with a correction at tick six remain unresolved.",
        "",
        "The [station design](stations.md) combines recorded FetchPush trials. At each fixture, each station independently draws one of 18 equally likely hidden settings. All stations use the same initial geometry and calibration schedule. One uniformly sampled station, one of two faces and one of five angles are requested after storage. A success is a 30 mm placement within 10° of the requested yaw, satisfying the original workspace and upright tests.",
        "",
        "## A bound independent of the two tested decoders",
        "",
        "The packed GRU holds one learned code per station, with 24 bits altogether. A local record system can serve up to B stations. We even grant a third record with free addressing, plus a controller that knows the hidden physics at every served station. Percent success is followed by an upper bound on the gain over the packed GRU in percentage points. These numbers bound performance. They do not show that the ideal scores are achievable.",
        "",
        "| Stations | Bits per GRU state | Packed GRU | B = 2 ceiling | Gain limit [95%] | B = 3 ceiling | Gain limit [95%] |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STATIONS:
        lines.append(f"| {s} | {24//s} | {fmt(s,'codebook')} | {fmt(s,'station_local_2')} | {fmt(s,'local_lead_2',True)} | {fmt(s,'station_local_3')} | {fmt(s,'local_lead_3',True)} |")
    lines += [
        "",
        "**Scope.** Selection may inspect the entire joint outcome table. The set of served stations is fixed before the request. A missed station sees the fixture, its name, face, goal and the fact that it has no record. It can exploit what omission reveals. It cannot read other stations’ records, slot identities, a shared summary, a record count, a data-dependent clock or any other history. Such channels can communicate information about unserved stations. The bound concerns this addressing rule, regardless of the contents of each served station’s memory. It does not cover general 24-bit encoders. A policy that learns the requested station before writing also falls outside this result.",
        "",
        "### Proof",
        "",
        r"Fix a fixture and condition on any random coins independent of the hidden settings. Write $S$ for station count, $n=18$ for settings and $G=10$ for requests per station. Let $u(z,a,g)$ be measured success and $v(z,g)=\max_a u(z,a,g)$. For a station whose fallback action map is $f$, define",
        "",
        r"$$L_f(z)=\sum_{g=1}^G [v(z,g)-u(z,f(g),g)].$$",
        "",
        r"This counts attainable successes the fallback misses. Each station may use a different $f$. We optimize over all such maps, including ones designed around which stations the writer skips. For each realized joint setting, an all-knowing writer may serve the $B$ largest misses, leaving the sum of the other misses, denoted by $R_B$. Thus the actual expected misses are at least $\mathbb E R_B$. This grants outcome-dependent service, so the no-record event need not be independent of the physical state.",
        "",
        r"For each integer $t=0,\ldots,G$, minimize the total clipped misses over every fallback. An exact computation uses all $2^{18}$ subsets $D$ of physical settings",
        "",
        r"$$h(t)=\min_f\sum_z\min(L_f(z),t)=\min_D\left[t(n-|D|)+\sum_g\min_a\sum_{z\in D}(v(z,g)-u(z,a,g))\right].$$",
        "",
        r"For a fixed map, pay either its actual misses or the cap at each setting. On the untrimmed settings $D$, the action can then be optimized separately for each request. The minimum of these affine functions is concave and nondecreasing, with $h(0)=0$ and slopes in $[0,n]$. Hence $q_t=(h(t)-h(t-1))/n$ is a valid survival function for an integer random variable $X$ with $\Pr(X\ge t)=q_t$. By summing tails, $\mathbb E\min(X,t)=h(t)/n\le\mathbb E\min(L_f,t)$ for every map and cap.",
        "",
        r"With other misses fixed, $R_B$ as a function of a single miss $x$ equals a constant plus $\min(x,t)$, where $t$ is the $B$-th largest other miss, or zero if $B\ge S$. Before assignment, station settings are independent conditional on the fixture. Therefore replacing each station’s miss by an independent copy of $X$, one at a time, can only lower expected residual misses. The minimizing maps for different caps need not coincide, which makes this a relaxation. At each level $t$ the number of surrogate misses at or above that level is $N_t\sim\mathrm{Binomial}(S,q_t)$. Removing the largest $B$ discards up to $B$ at each level. This proves",
        "",
        r"$$\Pr(\mathrm{success})\le\frac{\sum_{z,g}v(z,g)}{nG}-\frac1{SG}\sum_{t=1}^G\mathbb E[(N_t-B)_+].$$",
        "",
        "### What if the controller can change course?",
        "",
        "We also let each unserved station commit only to an initial stroke and choose the best continuation with perfect state knowledge at tick six. The same proof applies after replacing each of the four prefix returns with the best of its four continuations. The comparator remains the original packed GRU choosing a complete command. Matching its feedback capability could further reduce headroom.",
        "",
        "| Stations | B = 2 ceiling | Gain limit [95%] | B = 3 ceiling | Gain limit [95%] |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in STATIONS:
        lines.append(f"| {s} | {fmt(s,'tick6_2')} | {fmt(s,'tick6_lead_2',True)} | {fmt(s,'tick6_3')} | {fmt(s,'tick6_lead_3',True)} |")
    lines += [
        "",
        "## Exact expectations for the frozen models",
        "",
        "The [original calculation](address.md) used 32 balanced blocks of 18 joint profiles per fixture. The following expectations include all possible independent draws. Every stored subset is common to the ten requests. The set model consumes up to B records. The GRU restarts from its initial state and consumes the same kind of retrieved subsequence, despite being trained on complete streams. The GRU and set model have different deployment functions. The success columns are privileged ceilings in percent. The paired difference is in percentage points.",
        "",
        "| Stations | B | Set model | GRU in time order | GRU in best order | Better model in time order | Better model and order | Model and order per request | Fixed empty model | Fixed empty minus packed GRU [95%] |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STATIONS:
        for b in (2,3):
            entries = [fmt(s,f"{k}_{b}") for k in ("set_model","gru","gru_order","either","either_order","request_choice","fixed_empty")]
            lines.append(f"| {s} | {b} | "+" | ".join(entries)+f" | {fmt(s,f'minus_codebook_fixed_empty_{b}',True)} |")
    lines += [
        "",
        f"We checked all 1, 8, 56 and 336 distinct ordered sequences for zero to three records. Reordering changed {changes} action choices for the set model. The best shared order uses the realized outcomes averaged over the ten requests before choosing a permutation. The per-request choice lets an oracle pick the decoder and order after receiving the request, without changing the retained records. The three columns that freely mix models permit choosing the decoder using outcomes even for an empty station. That extra information falls outside the station-local theorem. The fixed-empty check restores the set model whenever a station has no records and allows per-request choice at served stations. Every such score, along with every single-model score, lies below the corresponding local bound on each fixture and seed. All bounds permit using fewer than B records. The order sensitivity grants free order information.",
        "",
        r"For fixed decoder permissions let $V_z(j)$ count the best number of successes for setting $z$ using $j$ records. Start from a zero vector and, for each new station, update the best total at capacities $k=0,1,2,3$ by",
        "",
        r"$$D'(k)=\max_{0\le j\le k}\{D(k-j)+V_z(j)\}.$$",
        "",
        f"Subtract the empty-record total before grouping identical vectors. Each of the 18 possible outcomes increments the mass of its successor by the current vector’s multiplicity. The expected empty-record total is added back exactly. At most {peak:,} distinct vectors sufficed at any layer. Multiplicities sum to 18 raised to the number of stations, reaching {18**8:,} assignments at eight stations. Integer arithmetic is used until division by the number of assignments and requests.",
        "",
        "## Checks and interpretation",
        "",
        f"- Direct enumeration of record allocations reproduces all {original:,} archived chronological fixture, method, seed and capacity estimates on the sampled blocks. The largest shift in an overall chronological mean from replacing sampling with the full product was {100*maxdelta:.4f} percentage points.",
        "- We also enumerated every joint assignment at two stations on all fixtures, and at four stations on the first fixture, for each model variant and seed. Integer totals matched the recursion. Reconstructing the packed control from its frozen GRU, training-only centers and an index per station reproduced each archived fixture score.",
        "- On 12 small random outcome tables we enumerated all 4,096 combinations of station-specific fallback maps and all 256 joint settings for each table. The clipped-miss bound always held. A weaker check in the data file lets the oracle assign service separately for each pair in a partition of the ten requests. It optimizes all two-request fallback maps by their probabilities of one or more misses and two misses. It then uses the tightest such partition.",
        "- The 95% intervals resample 48 development fixtures 20,000 times using seed 191223 after averaging over fitted seeds 17, 29 and 43. These are exploratory intervals conditional on the fitted models, without adjustment for multiple comparisons. Exact integration removes sampling error over assignments within a fixture. It leaves uncertainty over new fixtures and dynamics.",
        "- The figures use instrumented calibration and the original action tables. No additional simulation or training took place. This is a test of how much a local addressing scheme can retain on these distributions. It does not establish superiority of a learned selector.",
        "",
        "[Audit code](../../scripts/aggregate_results/fetch_turn_exact.py) · [Per-fixture and per-seed results](exact.json) · [Original balanced sample](address.json) · [Simulator checks](audit.md)",
    ]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    with torch.no_grad():
        data = reconstruct()
    report = render(data)
    with (OUT/"exact.json").open("x") as f:
        json.dump(data,f,allow_nan=False)
    with (OUT/"exact.md").open("x") as f:
        f.write(report)
    print(report)
