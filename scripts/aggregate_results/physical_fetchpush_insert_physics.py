"""Check the compound cube inertias, verify real contacts and enumerate matched alternatives."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.aggregate_results import physical_fetchpush_physics as A

OUT, WORK, mj = A.OUT, A.WORK, A.mj
TARGET = OUT/"insert_physics.json"
CASES = ((50,10),(50,5),(25,10),(25,5))
SIGNS = (0,-1,1)
RNG = {"dev":29091,"train":29092}


def read(split):
    anchor, original = A.read(split)
    f = WORK/f"insert_{split}.npz"
    stamp = json.loads((OUT/f"insert_{split}.json").read_text())
    assert [stamp[key] for key in ("sha256","anchor","source","generator","protocol")] == [
            A.digest(f),original["sha256"],A.digest(A.ROOT/"scripts/evaluate/physical_fetchpush_insert.py"),
            original["source"],A.digest(OUT/"insert.md")]
    add = dict(np.load(f,allow_pickle=False))
    assert set(add)==set(anchor)
    n = len(anchor["seed"])
    assert stamp["n"]==n and stamp["trials"]==n*18*16 and stamp["repeats"]==18*n
    assert stamp["exits"]==int(add["violation"].sum())
    for name in ("state","history","sequence","mu","mass","seed"):
        np.testing.assert_array_equal(add[name],anchor[name])
    assert all(np.isfinite(v).all() for v in add.values())
    return anchor,add,stamp


def cross(uniform,added):
    n = len(uniform)
    assert uniform.shape[:2]==(n,9) and added.shape[:2]==(n,18)
    out = np.empty((n,27,*uniform.shape[2:]),uniform.dtype)
    out[:,0::3] = uniform
    out[:,1::3] = added[:,::2]
    out[:,2::3] = added[:,1::2]
    return out


def check_labels(bank,mm,deg):
    displacement = bank["xyz"][...,-1,:]-bank["history"][:,None,None,-1,3:6]
    displacement[...,0] += .10
    selected = (np.square(displacement).sum(3) < (mm/1000)**2)
    R = bank["axes"][...,-1,:,:]
    upright = R[...,2,2]>=np.cos(np.deg2rad(10.))
    direction = np.arctan2(R[...,1,0],R[...,0,0])
    yaw = np.cos(direction[...,None]-np.deg2rad([-30,-15,0,15,30])) >= np.cos(np.deg2rad(deg))
    ok = (~bank["violation"] & selected & upright)[...,None] & yaw
    reference = (~bank["violation"] & (bank["distance"]<mm*.001) & (bank["tilt"]<=10.))[...,None]
    np.testing.assert_array_equal(ok,reference & (bank["yaw_error"]<=deg))
    if (mm,deg)==CASES[0]:
        np.testing.assert_array_equal(ok,bank["pose"])
    return ok


def summarize(values,samples):
    values = values.reshape(len(values),-1).mean(1)
    return dict(mean=float(values.mean()),ci=np.quantile(values[samples].mean(1),[.025,.975]).tolist(),
                families=values.tolist())


def value(y,draws):
    n = len(y)
    assert y.shape==(n,27,16,5)
    grid = y.reshape(n,3,3,3,16,5)
    groups = {"joint":y[:,None]}
    for k,name in enumerate(("friction","mass","insert"),1):
        groups[name] = np.moveaxis(grid,k,3).reshape(n,9,3,16,5)
    raw = {}
    for name,w in groups.items():
        ability = w.any(3)
        attainable = ability.sum(2)
        counts = w.sum(2)
        best = counts.max(2)
        regret = attainable-best
        common = (w==ability[:,:,:,None,:]).all(2).any(2)
        np.testing.assert_array_equal(common,regret==0)
        metrics = dict(state=attainable/w.shape[2],common=best/w.shape[2],gain=regret/w.shape[2],
                       no_common=~common,changed=(w.any(2)!=w.all(2)).mean(2),
                       tied=(counts==best[:,:,None,:]).sum(2)>1)
        for key,v in metrics.items():
            raw[name+"_"+key] = summarize(v,draws)
    uniform = y[:,::3]
    earlier = uniform.any(2).mean(1)-uniform.mean(1).max(1)
    raw["uniform_gain"] = summarize(earlier,draws)
    raw["delta_over_uniform"] = summarize(np.asarray(raw["joint_gain"]["families"])-earlier.mean(1),draws)
    # Post hoc reverse conditioning. Reveal only one variable, marginalizing the other two.
    common = y.sum(1).max(1)
    peak = y.any(2).sum(1)
    for j,name in enumerate(("friction","mass","insert"),1):
        hidden = tuple(axis for axis in (1,2,3) if axis!=j)
        single = grid.sum(hidden).max(2).sum(1)
        assert ((common<=single)&(single<=peak)).all()
        raw["only_"+name] = summarize(single/27,draws)
        raw["only_"+name+"_gain"] = summarize((single-common)/27,draws)
        raw["after_"+name] = summarize((peak-single)/27,draws)
    return raw


def compare(anchor,added):
    n = len(anchor["seed"])
    draws = np.random.default_rng(191223).integers(0,n,(20000,n))
    cases = {}
    for mm,deg in CASES:
        y = cross(check_labels(anchor,mm,deg),check_labels(added,mm,deg))
        stats = cases[f"pose_{mm}_{deg}"] = value(y,draws)
        print(n,mm,deg,{k:round(100*v["mean"],3) for k,v in stats.items()
                       if k.endswith("_gain") or k=="joint_common"},flush=True)
    return cases


def plan(split):
    start,n,_ = A.SPLITS[split]
    menu = [(int((j*3+k)%9),j) for j in range(16) for k in (range(3) if split=="dev" else range(3,9))]
    i,j = np.asarray(menu).T
    seed = np.arange(start,start+n)[:,None]
    forbidden = j==(seed+5*i)%16
    for sign in SIGNS[1:]:
        forbidden |= j==(seed+7*i+sign)%16
    matrix = np.random.default_rng(RNG[split]).random((n,n))+(n+1)*forbidden
    row,col = A.linear_sum_assignment(matrix)
    assert not forbidden[row,col].any()
    return [menu[j] for j in col]


def moments(mass,sign):
    """Independent inertia of each component about the combined center."""
    fractions = np.array([.3,.7]) if sign else np.array([1.,0.])
    center = np.array([[0.,0.,0.],[0.,sign*.020,0.]])
    side = np.array([[.05,.05,.05],[.05,.01,.05]])
    offset = fractions@center
    relative = center-offset
    diag = ((side**2).sum(1,keepdims=True)-side**2)/12.
    delta = (relative**2).sum(1,keepdims=True)-relative**2
    return offset,mass*(fractions@(diag+delta))


def verify(e,state,mu,mass,sign,history):
    m,d = e.model,e.data
    box = m.body("object0")
    if sign:
        m.body_sameframe[box.id] = 0
        box.ipos[:] = [0.,.014*sign,0.]
        box.mass[0] = mass
        uniform = .05**2/6.
        side = .30*uniform+.70*(.05**2+.01**2)/12+.30*.70*.02**2
        box.inertia[:] = mass*np.array([side,uniform,side])
        m.geom("object0").friction[0] = .1
        m.geom(m.body("table0").geomadr[0]).friction[0] = mu
        mj.mj_setConst(m,d)
        mj.mj_setState(m,d,state,A.STATE)
        mj.mj_forward(m,d)
        assert not m.body_sameframe[box.id]
    else:
        A.restore(e,state,mu,mass,history)
    offset,inertia = moments(mass,sign)
    assert box.mass[0]==mass
    np.testing.assert_allclose(box.inertia,inertia,rtol=0,atol=1.e-16)
    np.testing.assert_allclose(box.ipos,offset,rtol=0,atol=1.e-16)
    np.testing.assert_array_equal(m.geom("object0").size,[.025,.025,.025])
    np.testing.assert_array_equal(e._get_obs()["observation"],history)
    current = np.empty(mj.mj_stateSize(m,A.STATE))
    mj.mj_getState(m,d,current,A.STATE)
    np.testing.assert_array_equal(current,state)
    pose = d.body("object0")
    local = pose.xmat.reshape(3,3).T@(pose.xipos-pose.xpos)
    np.testing.assert_allclose(local,offset,rtol=0,atol=1.e-14)
    return float(np.max(abs(local-offset))),float(np.max(abs(inertia-box.inertia)))


def audit(split):
    base,extra,stamp = read(split)
    n = len(base["seed"])
    reports = compare(base,extra)
    bare,loaded = (A.gym.make("FetchPush-v4").unwrapped for _ in range(2))
    loaded.reset(seed=0)
    original = A.check_bank(base,bare)
    added = A.check_bank(extra,loaded)
    max_offset,max_inertia = 0.,0.
    samples = []
    for j,(sibling,command) in enumerate(plan(split)):
        mu,mass,state = A.reset(bare,base["seed"][j],base,j)
        for i in range(9):
            for sign in SIGNS:
                env = loaded if sign else bare
                bank = extra if sign else base
                track,weight = mu[i//3],mass[i%3]
                x,z = verify(env,state,track,weight,sign,base["history"][j,-1])
                max_offset = max(max_offset,x)
                max_inertia = max(max_inertia,z)
                if i!=sibling:
                    continue
                idx = 2*i+int(sign>0) if sign else i
                mj.mj_setState(env.model,env.data,state,A.STATE)
                mj.mj_forward(env.model,env.data)
                row = A.replay(env,bank,j,idx,command,track,weight)
                pose = env.data.body("object0")
                est = pose.xmat.reshape(3,3).T@(pose.xipos-pose.xpos)
                np.testing.assert_allclose(est,moments(weight,sign)[0],atol=1.e-14,rtol=0)
                samples.append(dict(**row,arrangement=sign,material=i,crossed=3*i+SIGNS.index(sign)))
    assert len(samples)==3*n
    assert {(r["material"],r["command"],r["arrangement"]) for r in samples} == {
            (i,j,s) for i,j in plan(split) for s in SIGNS}
    bare.close()
    loaded.close()
    contact_counts = Counter(name for row in samples for name in row["contacts"])
    nonexit = Counter(name for row in samples if not row["observed_exit"] for name in row["contacts"])
    stats = dict(starts=27*n,max_com_error_m=max_offset,max_inertia_error_kg_m2=max_inertia,
                 monitored=len(samples),substeps=sum(r["substeps"] for r in samples),
                 missing_hand_contact=sum(r["first_contact"] is None for r in samples),
                 max_friction_error=max(r["material_error"] for r in samples),
                 max_horizontal_drift_m=max(r["horizontal_drift_m"] for r in samples),
                 observed_exits=sum(r["observed_exit"] for r in samples),
                 substep_exits=sum(r["substep_exit"] for r in samples),
                 exit_disagreements=sum(r["observed_exit"]!=r["substep_exit"] for r in samples),
                 contacts=dict(contact_counts),nonexit_contacts=dict(nonexit))
    print(split,stats,flush=True)
    return dict(meta=stamp,checks=stats,metrics=reports,uniform=original,insert=added,replays=samples)


def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    then = perf_counter()
    assert sorted(plan("train")+plan("dev"))==list(product(range(9),range(16)))
    reports = {split:audit(split) for split in ("dev","train")}
    plan_text = (OUT/"insert_physics.md").read_bytes().split(b"\n## Results")[0]
    inputs = [Path(__file__),Path(A.__file__),OUT/"protocol.md",OUT/"precision.md",OUT/"insert.md"]
    inputs += [OUT/f"{t}{s}.json" for t in ("","insert_") for s in ("dev","train")]
    evidence = dict(reports=reports,index="9*friction + 3*mass + arrangement",arrangements=SIGNS,
                    samples=RNG,bootstrap=dict(seed=191223,draws=20000,unit="setup"),
                    hashes={str(f.resolve().relative_to(A.ROOT)):A.digest(f) for f in inputs},
                    plan=A.sha256(plan_text).hexdigest(),seconds=perf_counter()-then,
                    versions=dict(mujoco=mj.__version__,gym=A.gym.__version__,numpy=np.__version__,
                                  gymnasium_robotics=A.gymnasium_robotics.__version__))
    with TARGET.open("x") as f:
        json.dump(evidence,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
