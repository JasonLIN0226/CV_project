"""Independent checks of the FetchPush-v4 pose archives and F1 state value."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import gymnasium_robotics
import mujoco as mj
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/physical_fetchpush_20261214"
WORK = ROOT/"build/fetchpush"
TARGET = OUT/"physics.json"
MENU = list(product((.25,.45,.70,1.),(-.24,-.08,.08,.24)))
SPLITS = {"train":(40500,96,26153),"dev":(40600,48,26154)}
STATE = mj.mjtState.mjSTATE_INTEGRATION
TASKS = ("pose","rotate","translate")
HAND = ("robot0:gripper_link","robot0:l_gripper_finger_link","robot0:r_gripper_finger_link")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(split):
    record = json.loads((OUT/f"{split}.json").read_text())
    f = WORK/f"{split}.npz"
    assert [record[k] for k in ("sha256","source","restore","protocol")] == [digest(p) for p in
            [f,ROOT/"scripts/evaluate/physical_fetchpush_pose.py",ROOT/"scripts/evaluate/physical_fetch_launch.py",
             OUT/"protocol.md"]]
    bank = dict(np.load(f,allow_pickle=False))
    start,n,_ = SPLITS[split]
    np.testing.assert_array_equal(bank["seed"],np.arange(start,start+n))
    np.testing.assert_array_equal(bank["seed"],record["seeds"])
    np.testing.assert_array_equal(MENU,record["menu"])
    assert bank["history"].shape==(n,4,25)
    assert record["trials"]==n*9*16 and record["replays"]==n*9 and record["n"]==n
    assert all(np.isfinite(x).all() for x in bank.values())
    assert record["exits"]==int(bank["violation"].sum())
    return bank,record


def command_table():
    out = np.zeros((16,22,4))
    for i,(speed,r) in enumerate(MENU):
        v = np.clip(4.-np.arange(22)*speed,0.,speed)
        out[i,:,0],out[i,:,1] = -v,r*v
    np.testing.assert_allclose(out[:,:,0].sum(1),-4,rtol=0,atol=1e-14)
    assert np.abs(out).max()<=1.
    return out


def check_bank(bank,e):
    m = e.model
    half = m.geom(m.body("table0").geomadr[0]).size[:2]
    p = bank["xyz"]
    a = command_table()[:,:,:2]
    np.testing.assert_array_equal(bank["action"],np.broadcast_to(a,bank["action"].shape))
    np.testing.assert_allclose(bank["effort"],(bank["action"]**2).sum((-1,-2)),rtol=0,atol=1e-14)
    clear = half-np.abs(p[...,:2]-m.body("table0").pos[:2])
    violation = (clear<0).any((-1,-2)) | (p[...,2]<.39).any(-1)
    np.testing.assert_array_equal(violation,bank["violation"])
    R = bank["axes"]
    orth = float(abs(R.swapaxes(-1,-2)@R-np.eye(3)).max())
    det = float(abs(np.linalg.det(R)-1.).max())
    assert max(orth,det)<1.e-12
    u = R[...,-1,:,0]
    z = R[...,-1,:,2]
    yaw = np.degrees(np.arctan2(u[...,1],u[...,0]))
    tilt = np.degrees(np.arctan2(np.hypot(z[...,0],z[...,1]),z[...,2]))
    err = np.abs(np.angle(np.exp(1j*np.radians(yaw[...,None]-np.arange(-30,31,15))),deg=True))
    np.testing.assert_allclose(err,bank["yaw_error"],atol=1e-12,rtol=0)
    np.testing.assert_allclose(yaw,bank["yaw"],atol=1e-12,rtol=0)
    np.testing.assert_allclose(tilt,bank["tilt"],atol=3e-6,rtol=0)
    delta = p[...,-1,:]-bank["history"][:,None,None,-1,3:6]
    np.testing.assert_array_equal(delta,bank["delta"])
    dist = np.sqrt((delta[...,0]+.1)**2+(delta[...,1:]**2).sum(-1))
    trans = np.sqrt((delta[...,0,None]+np.arange(60,181,30)/1000.)**2+(delta[...,1:]**2).sum(-1,keepdims=True))
    np.testing.assert_allclose(dist,bank["distance"],atol=1.e-15,rtol=0)
    np.testing.assert_allclose(trans,bank["distances"],atol=1.e-15,rtol=0)
    rotate = (err<=10)&(tilt[...,None]<=10)&~violation[...,None]
    np.testing.assert_array_equal(rotate,bank["rotate"])
    np.testing.assert_array_equal(rotate&(dist[...,None]<.05),bank["pose"])
    np.testing.assert_array_equal((trans<.05)&~violation[...,None],bank["translate"])
    return dict(launches=int(yaw.size),poses=int(p.size//3),labels=int(3*rotate.size),exits=int(violation.sum()),
                min_edge_m=float(clear.min()),min_height_m=float(p[...,2].min()),max_tilt_deg=float(tilt.max()),
                yaw_range_deg=[float(yaw.min()),float(yaw.max())],determinant_error=det,orthogonality_error=orth,
                not_upright=int((tilt>10).sum()),label_counts={k:int(bank[k].sum()) for k in TASKS})


def effects(y,draws):
    n = len(y)
    assert y.shape==(n,9,16,5)
    split = y.reshape(n,3,3,16,5)
    stats = {}
    for name,v in (("joint",y[:,None]),("mass",split),("friction",split.swapaxes(1,2))):
        any_hit = v.any(3)
        peak = any_hit.sum(2)
        by_action = v.sum(2)
        common = by_action.max(2)
        shared = (v==any_hit[:,:,:,None]).all(2).any(2)
        np.testing.assert_array_equal(shared,peak==common)
        perfect = peak/v.shape[2]
        fixed = common/v.shape[2]
        change = (v.any(2)!=v.all(2)).mean(2)
        ties = (by_action==common[:,:,None]).sum(2)>1
        raw = dict(state=perfect,common=fixed,gain=perfect-fixed,no_common=~shared,changed=change,tied=ties)
        for key,values in raw.items():
            families = values.mean((1,2))
            stats[f"{name}_{key}"] = dict(mean=float(families.mean()),families=families.tolist(),
                           ci=np.quantile(families[draws].mean(1),[.025,.975]).tolist())
        assert np.all(fixed<=perfect)
    return stats


def plan(split):
    start,n,seed = SPLITS[split]
    cases = [(int((3*j+k)%9),j) for j in range(16) for k in (range(6) if split=="train" else range(6,9))]
    i,j = np.asarray(cases).T
    duplicates = ((np.arange(start,start+n)[:,None]+5*i)%16)==j
    cost = np.random.default_rng(seed).random((n,n))+duplicates*(n+1)
    rows,cols = linear_sum_assignment(cost)
    assert not duplicates[rows,cols].any()
    return [cases[k] for k in cols]


def reset(e,seed,bank,index):
    m,d = e.model,e.data
    cube = m.body("object0")
    table = m.geom(m.body("table0").geomadr[0])
    cube.mass[0] = 2.
    cube.inertia[:] = 2.*.05**2/6.
    table.friction[0] = m.geom("object0").friction[0] = 1.
    mj.mj_setConst(m,d)
    e.reset(seed=int(seed))
    rng = np.random.default_rng(seed)
    q = d.joint("object0:joint")
    q.qpos[:2] = e.initial_gripper_xpos[:2]-[.095,0.]+rng.uniform(-.002,.002,2)
    q.qpos[2:] = [.425,1,0,0,0]
    q.qvel[:] = 0.
    mj.mj_forward(m,d)
    recent = np.stack([e.step(np.zeros(4))[0]["observation"] for _ in range(6)])
    np.testing.assert_array_equal(recent[-4:],bank["history"][index])
    current = np.zeros(mj.mj_stateSize(m,STATE))
    mj.mj_getState(m,d,current,STATE)
    np.testing.assert_array_equal(current,bank["state"][index])
    friction = np.exp(rng.uniform(np.log(.16),np.log(.95),3))
    mass = np.exp(rng.uniform(np.log(1.),np.log(3.),3))
    np.testing.assert_array_equal(friction,bank["mu"][index])
    np.testing.assert_array_equal(mass,bank["mass"][index])
    np.testing.assert_array_equal(rng.permutation(16),bank["sequence"][index])
    return friction,mass,current


def restore(e,current,mu,mass,expected):
    m,d = e.model,e.data
    cube,box = m.body("object0"),m.geom("object0")
    cube.mass[0] = mass
    cube.inertia[:] = mass*(2.*box.size[0])**2/6.
    table = m.geom(m.body("table0").geomadr[0])
    box.friction[0],table.friction[0] = .1,mu
    mj.mj_setConst(m,d)
    mj.mj_setState(m,d,current,STATE)
    mj.mj_forward(m,d)
    np.testing.assert_array_equal(e._get_obs()["observation"],expected)
    assert cube.mass[0]==mass and table.friction[0]==mu
    np.testing.assert_allclose(cube.inertia,mass*(box.size**2+np.roll(box.size,1)**2)/3,
                               atol=1e-15,rtol=0.)
    return cube,box,table


def replay(e,bank,index,sibling,command,mu,mass):
    m,d = e.model,e.data
    obj,table = m.geom("object0").id,m.body("table0").geomadr[0]
    hand = {m.body(name).id:name for name in HAND}
    center,half = m.body("table0").pos[:2].copy(),m.geom(table).size[:2].copy()
    q = d.joint("object0:joint").qpos
    origin = q[:3].copy()
    force = np.zeros(6)
    contacts = Counter()
    values = dict(substeps=0,first_contact=None,drift_before_contact_m=0.,horizontal_drift_m=0.,min_edge_m=1.,min_height_m=1.,
                  normal_impulse_Ns=0.,material_error=0.)
    def advance(cmd):
        for _ in range(e.n_substeps):
            mj.mj_step(m,d)
            values["substeps"] += 1
            for j,c in enumerate(d.contact):
                a,b = c.geom
                if obj not in (a,b) and table not in (a,b):
                    continue
                mj.mj_contactForce(m,d,j,force)
                if force[0]<=0:
                    continue
                if obj in (a,b):
                    other = b if a==obj else a
                    body = m.geom_bodyid[other]
                    if other==table:
                        key = "cube_table"
                        values["material_error"] = max(values["material_error"],float(abs(c.friction[:2]-mu).max()))
                    elif body in hand:
                        key = "cube_"+hand[body]
                        values["material_error"] = max(values["material_error"],float(abs(c.friction[:2]-1.).max()))
                        values["normal_impulse_Ns"] += float(force[0]*m.opt.timestep)
                        if values["first_contact"] is None:
                            values["first_contact"] = values["substeps"]
                    else:
                        key = "cube_other_"+str(m.body(body).name)
                else:
                    other = b if a==table else a
                    body = m.geom_bodyid[other]
                    key = "hand_table" if body in hand else "table_other_"+str(m.body(body).name)
                contacts[key] += 1
            values["min_height_m"] = min(values["min_height_m"],float(q[2]))
            values["min_edge_m"] = min(values["min_edge_m"],float((half-abs(q[:2]-center)).min()))
            if values["first_contact"] is None:
                values["drift_before_contact_m"] = max(values["drift_before_contact_m"],float(np.linalg.norm(q[:3]-origin)))
                values["horizontal_drift_m"] = max(values["horizontal_drift_m"],float(np.linalg.norm(q[:2]-origin[:2])))
    e._mujoco_step = advance
    positions,axes = [],[]
    try:
        for cmd in command_table()[command]:
            positions.append(e.step(cmd)[0]["observation"][3:6])
            axes.append(d.body("object0").xmat.reshape(3,3).copy())
    finally:
        del e._mujoco_step
    k = index,sibling,command
    np.testing.assert_array_equal(positions,bank["xyz"][k])
    np.testing.assert_array_equal(axes,bank["axes"][k])
    assert values["substeps"]==440
    return dict(seed=int(bank["seed"][index]),sibling=sibling,command=command,mu=float(mu),mass=float(mass),
                observed_exit=bool(bank["violation"][k]),substep_exit=values["min_edge_m"]<0 or values["min_height_m"]<.39,
                contacts=dict(contacts),**values)


def audit(split,e):
    bank,meta = read(split)
    n = len(bank["seed"])
    all_data = check_bank(bank,e)
    draws = np.random.default_rng(191223).integers(0,n,(20000,n))
    metrics = {k:effects(bank[k],draws) for k in TASKS}
    print(split,all_data,flush=True)
    print(split,{k:[round(100*v[k2]["mean"],2) for k2 in ["joint_gain","mass_gain","friction_gain"]]
                 for k,v in metrics.items()},flush=True)
    samples = []
    for j,(sibling,command) in enumerate(plan(split)):
        mu,mass,state = reset(e,bank["seed"][j],bank,j)
        for k in range(9):
            restore(e,state,mu[k//3],mass[k%3],bank["history"][j,-1])
            if sibling==k:
                mj.mj_setState(e.model,e.data,state,STATE)
                mj.mj_forward(e.model,e.data)
                samples.append(replay(e,bank,j,k,command,mu[k//3],mass[k%3]))
    assert len(samples)==n
    per_contact = Counter(key for row in samples for key in row["contacts"])
    summary = dict(verified_starts=n*9,exact_replays=len(samples),substeps=sum(t["substeps"] for t in samples),
                   contact_trials=dict(per_contact),without_hand_contact=sum(t["first_contact"] is None for t in samples),
                   max_friction_error=max(t["material_error"] for t in samples),
                   max_early_drift_m=max(t["drift_before_contact_m"] for t in samples),
                   max_early_drift_xy_m=max(t["horizontal_drift_m"] for t in samples),
                   substep_exits=sum(t["substep_exit"] for t in samples),
                   mismatched_exits=sum(t["observed_exit"]!=t["substep_exit"] for t in samples),
                   min_edge_m=min(t["min_edge_m"] for t in samples),min_height_m=min(t["min_height_m"] for t in samples),
                   impulse_range_Ns=[f(t["normal_impulse_Ns"] for t in samples) for f in (min,max)])
    print(split,summary,flush=True)
    return dict(receipt=digest(OUT/f"{split}.json"),source=meta["source"],bank=meta["sha256"],
                archive=all_data,summary=summary,samples=samples,metrics=metrics)


def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    start = perf_counter()
    e = gym.make("FetchPush-v4").unwrapped
    m = e.model
    assert m.opt.timestep==.002 and e.n_substeps==20 and e.distance_threshold==.05
    assert m.body("object0").mass[0]==2 and e.block_gripper
    np.testing.assert_array_equal(m.geom("object0").size,[.025,.025,.025])
    np.testing.assert_allclose(m.body("object0").inertia,2.*.05**2/6.,atol=1e-15,rtol=0)
    assert sorted(plan("train")+plan("dev"))==list(product(range(9),range(16)))
    reports = {split:audit(split,e) for split in SPLITS}
    planmd = (OUT/"physics.md").read_bytes().split(b"\n## Results")[0]
    report = dict(reports=reports,source=digest(__file__),protocol=digest(OUT/"protocol.md"),
                  plan=sha256(planmd).hexdigest(),seeds=[26153,26154],bootstrap_seed=191223,draws=20000,
                  versions=dict(gym=gym.__version__,robotics=gymnasium_robotics.__version__,mujoco=mj.__version__,
                                numpy=np.__version__),seconds=perf_counter()-start)
    with TARGET.open("x") as h:
        json.dump(report,h,allow_nan=False,indent=2)


if __name__=="__main__":
    main()
