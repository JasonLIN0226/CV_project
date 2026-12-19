"""Evaluate interleaved contact histories against exactly compressed observation summaries."""
from itertools import combinations
from pathlib import Path
import json
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as base
from scripts.evaluate import physical_libero_camera_score as camera
from scripts.evaluate import physical_libero_e3 as e3
from scripts.evaluate import physical_libero_e4_collect as data

NF, NV = e3.NF, e3.NV
NORD = 12
N = NV*NORD
LIMIT = e3.LIMIT


def load(seed):
    rgb, _ = camera.read(seed)
    receipt = data.OUT/f"trials/seed_{seed}.json"
    path = data.CACHE/f"seed_{seed}.npz"
    rec = json.loads(receipt.read_text())
    assert rec["family"] == seed and rec["images"] == f.sha(path)
    assert rec["family_data"] == f.sha(f.OUT/f"families/seed_{seed}.json")
    assert rec["camera"] == f.sha(f.OUT/f"rgb_saved/seed_{seed}.json")
    assert rec["script"] == f.sha(Path(data.__file__))
    assert rec["protocol"] == f.sha(data.OUT/"protocol.md")
    assert rec["calls"] == 3*(data.duration(10)-data.duration(0))
    assert tuple(map(tuple,rec["trials"])) == data.PROBES[3:]
    with np.load(path, allow_pickle=False) as z:
        new = z["rgb"]
    for r, (profile, _) in enumerate(data.PROBES[3:]):
        np.testing.assert_array_equal(new[:,2*r], rgb[:,1+2*profile])
    assert np.array_equal(rgb[:1,-4:].repeat(3,0),rgb[:,-4:])
    return np.concatenate((rgb[:,:7],new,rgb[:,-4:]),1), rec


def orders(extra, ids=f.VAL):
    if extra not in data.CONDITIONS:
        raise ValueError("Unregistered condition")
    out = []
    for seed in ids:
        rng = np.random.default_rng([14521, seed, extra])
        for _ in range(NORD):
            order = [0]
            for i in rng.permutation(3+extra):
                order.extend([2*i+1,2*i+2])
            out.append(order)
    x = np.asarray(out,dtype=np.uint8).reshape(len(ids),NORD,-1)
    return x.repeat(3,0).reshape(len(ids)*3*NORD,-1)


def neighbor_counts(dist, y):
    mask = dist <= np.partition(dist,4,axis=-1)[...,4,None]
    total = mask.astype(np.int32) @ y.astype(np.int32).reshape(len(y),-1)
    return total.reshape(*dist.shape[:-1],*y.shape[1:])


def action(dist,y):
    return neighbor_counts(dist,y).argmax(-1)


def stream(d,order,cutoff):
    if d.dtype != np.int64 or d.shape[2] != NF:
        raise ValueError("Distance layout")
    state = np.zeros((len(order),NF),np.int64)
    for codes in order.T:
        obs = d[np.arange(len(order))//NORD,codes]
        np.add(state,obs,out=state,where=(codes < cutoff)[:,None])
    if state.nbytes != 288*len(order):
        raise ValueError("Retention cost")
    return state


def step(visible,y,goal=None):
    triple = visible.sum(axis=1)
    candidates = action(triple[:,None]-visible,y)
    all_values = neighbor_counts(triple,y)
    scores = np.take_along_axis(all_values[:,None],candidates[...,None],axis=-1)[...,0]
    return (scores.sum(-1) if goal is None else scores[:,:,goal]).argmax(1)


def paths(d,order,y,goal=None):
    keep = order[:,:2].copy()
    trail = [keep]
    source = np.arange(len(order))//NORD
    for incoming in order[:,2:].T:
        joined = np.column_stack((keep,incoming))
        visible = d[source[:,None],joined]
        drops = step(visible,y,goal)
        keep = joined[np.arange(3) != drops[:,None]].reshape(-1,2)
        trail.append(keep)
    return np.stack(trail,1)


def apply(table,ids):
    return np.take_along_axis(table,ids[...,None],axis=-1)[...,0].astype(float)


def reactive(y,recent):
    selected = np.full_like(recent,-1)
    raw = []
    for seed in (*f.FIT,*f.VAL):
        record = json.loads((f.OUT/f"press/seed_{seed}.json").read_text())
        file = e3.WORK/f"press/seed_{seed}.npz"
        assert record["observations"] == f.sha(file)
        with np.load(file,allow_pickle=False) as packet:
            raw.append(packet["rgb"])
    clips = np.concatenate(raw)
    for p in range(4):
        dist = camera.distance(clips[:,p],NF).astype(np.int64)
        stroke = action(dist, y[...,4*p:4*p+4])
        use = recent//4 == p
        selected[use] = 4*p+stroke[use]
    assert np.array_equal(selected//4,recent//4)
    return selected


def analyze(extra,x,dist,now,outcomes,prefix,current_controls,boot,archives):
    order = orders(extra)
    width = order.shape[1]
    y, test = outcomes[:NF], outcomes[NF:]
    n_goals = test.shape[1]
    source = np.arange(N)//NORD
    assert np.array_equal(np.sort(order,axis=1), np.broadcast_to(np.arange(width), order.shape))
    n = n_goals
    raw = camera.distance(x[:,:width],NF).astype(np.int64)
    recent = action(now,y)
    controls = {"recent":recent,"history":action(raw+now,y),"reactive":current_controls}
    pairs = np.asarray(list(combinations(range(width),2)))
    dp = dist[:,pairs].sum(axis=2)+now[:,None]
    a = action(dp,y)
    index = np.full((width,width),-1,dtype=np.int32)
    i,j = pairs.T
    index[i,j] = index[j,i] = np.arange(len(i))
    pair_outcomes = np.take_along_axis(test[:,None],a[...,None],axis=-1)[...,0].astype(float)
    single = action(dist[:,:width]+now[:,None],y)
    one = np.take_along_axis(test[:,None],single[...,None],axis=-1)[...,0].astype(float)
    all_sizes = np.concatenate((pair_outcomes,one,apply(test,recent)[:,None]),1)
    state = test.max(-1).astype(float)
    ceiling = pair_outcomes.max(1)
    assert (ceiling <= state).all()
    def shared(table):
        return table[np.arange(len(table)),table.sum(-1).argmax(1)]
    diagnostics = dict(oracle=state,reservoir=pair_outcomes.mean(1),singleton_per_goal=one.max(1),
                       singleton_shared=shared(one),pair_per_goal=ceiling,pair_shared=shared(pair_outcomes),
                       any_width_per_goal=all_sizes.max(1),any_width_shared=shared(all_sizes))
    def select(pair):
        idx = index[pair[:,0],pair[:,1]]
        if (idx == -1).any():
            raise ValueError("Repeated record")
        return a[source,idx]
    commands = {k:v[source] for k,v in controls.items()}
    for name,ids in dict(fifo=(-2,-1), coverage=(0,-1), contact=(1,-2), clock=(2,4)).items():
        commands[name] = select(order[:,ids])
    commands["scheduled"] = select(np.tile([2,4],(N,1)))
    for key,bound in (("stream_all",width),("stream_long",7)):
        sums = stream(dist,order,bound)
        assert np.array_equal(sums,dist[:,:bound].sum(1)[source])
        if bound == width:
            assert np.array_equal(raw[source],sums)
        commands[key] = action(sums+now[source],y)
    assert np.array_equal(commands["history"],commands["stream_all"])
    advance = []
    archives[prefix+"_order"] = order
    archives[prefix+"_pairs"] = a.astype(np.uint8)
    archives[prefix+"_singles"] = single.astype(np.uint8)
    for goal in (None,*range(n)):
        path = paths(dist,order,y,goal)
        archives[prefix+"_path_"+str(goal)] = path
        kept = path[:,-1]
        chosen = select(kept)
        confirm = action(now[source]+dist[source[:,None],kept].sum(1),y)
        np.testing.assert_array_equal(chosen,confirm)
        if goal is None:
            commands["causal"] = chosen
        else:
            advance.append(chosen[:,goal])
    commands["advance"] = np.stack(advance,1)
    scores = {k:apply(test[source],v) for k,v in commands.items()}
    for k,v in commands.items():
        archives[prefix+"_action_"+k] = v.astype(np.uint8)
    scores.update({k:v[source] for k,v in diagnostics.items()})
    assert np.all(scores["causal"].sum(-1)<=scores["pair_shared"].sum(-1))
    assert np.all(scores["advance"]<=scores["pair_per_goal"])
    means = {k:v.reshape(len(f.VAL),-1).mean(1) for k,v in scores.items()}
    baselines = ("recent","reactive","reservoir","fifo","contact","clock","scheduled","coverage",
                 "stream_all","stream_long")
    top = max(baselines,key=lambda k:means[k].mean())
    effects = {}
    for k in ("history","causal","advance","pair_shared","pair_per_goal","any_width_per_goal"):
        for j in dict.fromkeys((*baselines,"causal","singleton_per_goal")):
            if k != j:
                effects[k+"_minus_"+j] = base.stats(means[k]-means[j],boot)
    gain = np.mean(means["history"]-means["recent"])
    recovery = np.mean(means["causal"]-means["recent"])
    cap = np.mean(means["any_width_per_goal"]-means[top])
    margin = np.mean(means["causal"]-means[top])
    return dict(steps=data.duration(extra),observations=width,pairs=len(pairs),trials=len(order),
                causal_calls=4*(width-2)+1, point_gates=dict(gain=gain,recovery=recovery/gain if gain>0 else None,
                margin=margin,ceiling_margin=cap,survives=bool(gain>=.15 and recovery>=.7*gain and margin>=.1)),
                strongest=top,metrics={k:base.stats(z,boot) for k,z in means.items()},effects=effects)


def main():
    start = time.perf_counter()
    ids = (*f.FIT,*f.VAL)
    packets = [load(i) for i in ids]
    x = np.concatenate([v[0] for v in packets])
    assert x.shape==(84,31,128,128,3)
    dist = np.stack([camera.distance(x[:,i],NF) for i in range(27)],1).astype(np.int64)
    now = camera.distance(x[:,-4:],NF).astype(np.int64)
    assert np.array_equal(now,now[::3].repeat(3,0))
    outcomes = base.outcomes([s for i in ids for s in base.load(i)["siblings"]])
    draws = np.random.default_rng(65433).integers(0,len(f.VAL),(20_000,len(f.VAL)))
    archive = {}
    results = {}
    original = json.loads((f.OUT/"e3.json").read_text())
    for name,table in outcomes.items():
        y = table[:NF]
        reactive_arm = reactive(y,action(now,y))
        results[name] = {}
        for k in data.CONDITIONS:
            prefix = name+"_"+str(k)
            row = analyze(k,x,dist,now,table,prefix,reactive_arm,draws,archive)
            if name=="precision":
                for tag, prior in (("recent","recent"),("reactive","reactive"),("scheduled","fixed"),("stream_long","history")):
                    assert np.array_equal(archive[prefix+"_action_"+tag],np.asarray(original["actions"][prior]).repeat(NORD,0))
            print(name,k,row["strongest"],row["point_gates"])
            for arm in ("history","clock","scheduled","causal","advance","pair_shared","any_width_per_goal"):
                print(arm,round(row["metrics"][arm]["points"],2))
            results[name][k] = row
    evidence = data.OUT/"evidence.npz"
    if evidence.exists():
        with np.load(evidence,allow_pickle=False) as stored:
            assert set(archive)==set(stored.files)
            for key in archive:
                np.testing.assert_array_equal(stored[key],archive[key])
    else:
        with evidence.open("xb") as dst:
            np.savez_compressed(dst,**archive)
    summary = dict(source=f.sha(Path(__file__)),protocol=f.sha(data.OUT/"protocol.md"),
                   e3=f.sha(f.OUT/"e3.json"), trials={str(i):f.sha(data.OUT/f"trials/seed_{i}.json") for i in ids},
                   seconds=time.perf_counter()-start, worker_seconds=sum(item[1]["elapsed"] for item in packets),
                   simulator_steps=sum(item[1]["calls"] for item in packets),
                   contact_trials=sum(int(np.count_nonzero(item[1]["contacts"])) for item in packets),
                   persistent_bytes=LIMIT,stream_bytes=NF*8, orders_per_family=NORD,
                   train=f.FIT, validation=f.VAL, archive=f.sha(evidence), bootstrap=65433,
                   observations=results)
    path = data.OUT/"summary.json"
    text = json.dumps(summary,indent=2,allow_nan=False)+"\n"
    if path.exists():
        old, new = json.loads(path.read_text()),json.loads(text)
        new["seconds"] = old["seconds"]
        if new != old:
            raise ValueError("Changed evaluation")
    else:
        with path.open("x") as dst:
            dst.write(text)


if __name__ == "__main__":
    main()
