"""Independent reconstruction of two-puck FetchSlide resets, impacts and outcomes."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import gymnasium as gym
import gymnasium_robotics as robotics
import mujoco as mj
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/"build/fetch_qualification"
OUT=ROOT/"runs/physical_fetch_20261213"
DRIVE=np.arange(5,21)/20
CAL=np.array([4,6,7,8,10,11,12,14])
GOALS=np.arange(60,261,50)/1000
MODE=mj.mjtState.mjSTATE_INTEGRATION
SPLITS={"train":(25100,96,29051),"dev":(25300,48,29052)}
CHECK=np.testing.assert_array_equal


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-13,rtol=0)


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def summary(x):
    a=np.asarray(x).astype(float)
    assert np.isfinite(a).all()
    return dict(n=a.size,mean=a.mean(),min=a.min(),median=np.median(a),p95=np.percentile(a,95),max=a.max())


def fork():
    e=gym.make("FetchSlide-v4").unwrapped
    old=e.model
    scene=Path(e.fullpath)
    xml=ET.parse(scene).getroot()
    for node in xml.iter():
        for key in ("meshdir","texturedir","file"):
            if key in node.attrib:
                node.set(key,str((scene.parent/node.get(key)).resolve()))
    world=xml.find("worldbody")
    clone=deepcopy(world.find("./body[@name='object0']"))
    for item in clone.iter():
        item.set("name",item.get("name").replace("object0","object1"))
    world.append(clone)
    e.model=m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
    e.data=mj.MjData(m)
    e._model_names=e._utils.MujocoModelNames(m)
    e._utils.reset_mocap_welds(m,e.data)
    e.initial_qpos=np.concatenate((e.initial_qpos,[1.4,.75,.42,1,0,0,0]))
    e.initial_qvel=np.concatenate((e.initial_qvel,np.zeros(6)))
    m.geom("table0").friction[0]=.02
    assert m.nq==old.nq+7 and m.nv==old.nv+6 and m.nbody==old.nbody+1
    assert m.ngeom==old.ngeom+1 and m.nsite==old.nsite+1
    assert e.n_substeps==20 and m.opt.timestep==.002 and e.block_gripper
    assert e.distance_threshold==.05
    CHECK(m.jnt_type[:old.njnt],old.jnt_type)
    CHECK(m.body_mass[:old.nbody],old.body_mass)
    CHECK(m.body_inertia[:old.nbody],old.body_inertia)
    CHECK(m.geom_size[:old.ngeom],old.geom_size)
    CHECK(m.geom_pos[:old.ngeom],old.geom_pos)
    for k in range(2):
        name=f"object{k}"
        body=m.body(name)
        assert m.joint(name+":joint").type[0]==mj.mjtJoint.mjJNT_FREE
        assert m.geom(name).type[0]==mj.mjtGeom.mjGEOM_CYLINDER
        assert m.geom(name).bodyid[0]==body.id and m.site(name).bodyid[0]==body.id
        CHECK(m.geom(name).size,[.025,.02,0])
        CHECK(m.site(name).pos,[0,0,0])
        CHECK(body.inertia,old.body("object0").inertia)
        assert body.mass[0]==2
    e.base=m.body("object0").inertia.copy()
    return e


def configure(e,profile):
    assert np.asarray(profile).shape==(2,2)
    for k,(mu,mass) in enumerate(profile):
        obj=f"object{k}"
        b=e.model.body(obj)
        b.mass[0]=mass
        b.inertia[:]=e.base*mass/2
        e.model.geom(obj).friction[0]=mu
        transverse=mass*(3*.025**2+.04**2)/12
        same(b.inertia,[transverse,transverse,mass*.025**2/2])
    mj.mj_setConst(e.model,e.data)


def sense(e):
    obs=np.concatenate([e.data.site(name).xpos for name in ("robot0:grip","object0","object1")])
    for k in range(2):
        CHECK(obs[3+3*k:6+3*k],e.data.joint(f"object{k}:joint").qpos[:3])
    return obs


def state(e):
    x=np.empty(mj.mj_stateSize(e.model,MODE))
    mj.mj_getState(e.model,e.data,x,MODE)
    return x


def reset(e,s):
    mj.mj_setState(e.model,e.data,s,MODE)
    mj.mj_forward(e.model,e.data)
    CHECK(s,state(e))


def fixture(e,seed,active=None):
    configure(e,[(.1,2.),(.1,2.)])
    e.reset(seed=int(seed))
    x,y=e.initial_gripper_xpos[:2]
    rng=np.random.default_rng(seed)
    q=np.array([x+.095+rng.uniform(-.002,.002),y+rng.uniform(-.001,.001),.420])
    for j in range(2):
        offset=[.20*j,0.,0.] if active is None else ([0.,0.,0.] if active==j else [.15,.28,0.])
        joint=e.data.joint(f"object{j}:joint")
        joint.qpos[:]=np.r_[q+offset,1.,0.,0.,0.]
        joint.qvel[:]=0
    mj.mj_forward(e.model,e.data)
    h=[]
    for _ in range(6):
        r=e.step(np.zeros(4))[0]
        obs=sense(e)
        CHECK(obs[:6],r["observation"][:6])
        h.append(obs)
    return state(e),np.array(h[-4:])


def draws(seed):
    rng=np.random.default_rng(seed+613)
    profiles=np.exp(rng.uniform(np.log([.03,1.2]),np.log([.2,3.]),(2,3,2)))
    return profiles,rng.permutation(16)


def motion(h):
    assert h.shape[-2:]==(4,3)
    diff=(h[...,-1,:]-h[...,0,:])*1000
    return dict(endpoint_mm=summary(np.linalg.norm(diff,axis=-1)),
                endpoint_xy_mm=summary(np.linalg.norm(diff[...,:2],axis=-1)),
                max_step_mm=summary(np.linalg.norm(np.diff(h,axis=-2)*1000,axis=-1).max(-1)))


def singles():
    result={}
    for prefix in ("","patches_","load_","transfer_"):
        for part in (("in_range","smooth","rough") if prefix=="transfer_" else ("train","dev")):
            file=WORK/(prefix+part+".npz")
            with np.load(file,allow_pickle=False) as packet:
                h=packet["history"]
                assert h.shape[1:]==(4,6) and np.isfinite(h).all()
                result[file.stem]=dict(bank=digest(file),puck=motion(h[...,3:]),gripper=motion(h[...,:3]))
    return result


def invalid(e,pos):
    center=e.model.body("table0").pos[:2]
    span=e.model.geom("table0").size[:2]
    return (np.abs(pos[...,:2]-center)>span).any(-1)|(pos[...,2]<.39)


def idle(e,seed):
    profile,_=draws(seed)
    anchor,h=fixture(e,seed)
    start=h[-1,3:].reshape(2,3)
    paths=[]
    for a in profile[0]:
        for b in profile[1]:
            configure(e,[a,b])
            reset(e,anchor)
            CHECK(sense(e),h[-1])
            samples=[]
            for _ in range(26):
                e.step(np.zeros(4))
                samples.append(e.data.qpos[-14:].reshape(2,7)[:,:3].copy())
            paths.append(samples)
    xyz=np.array(paths)
    travel=xyz-start
    assert np.isfinite(xyz).all()
    out=invalid(e,xyz).any((1,2))
    d=np.linalg.norm(travel[:,-1,1,None]-GOALS[:,None]*[1,0,0],axis=-1)
    return dict(violation=out,success=(d<.05)&~out[:,None],end=travel[:,-1],
                max_motion=np.linalg.norm(travel,axis=-1).max(1))


def idle_audit(e,start,n):
    packet=[idle(e,i) for i in range(start,start+n)]
    axes=np.array([x["end"] for x in packet])*1000
    max_motion=np.array([x["max_motion"] for x in packet])*1000
    success=np.array([x["success"] for x in packet])
    return dict(shots=n*9,violations=sum(int(x["violation"].sum()) for x in packet),
                successful_goals=success.sum((0,1)).tolist(),
                pucks=[dict(final_norm_mm=summary(np.linalg.norm(axes[:,:,i],axis=-1)),
                             final_forward_mm=summary(axes[:,:,i,0]),max_motion_mm=summary(max_motion[:,:,i]))
                       for i in (0,1)])


def read(split):
    start,n,_=SPLITS[split]
    path=WORK/f"collision_{split}.npz"
    receipt=json.loads((OUT/f"collision_{split}.json").read_text())
    assert receipt["bank"]==digest(path)
    assert receipt["source"]==digest(ROOT/"scripts/evaluate/physical_fetch_collision.py")
    assert receipt["launcher"]==digest(ROOT/"scripts/evaluate/physical_fetch_launch.py")
    assert receipt["protocol"]==digest(OUT/"collision.md")
    assert (receipt["n"],receipt["seed"],receipt["trials"],receipt["repeats"])==(n,start,n*201,n*9)
    with np.load(path,allow_pickle=False) as z:
        d=dict(z)
    CHECK(d["seed"],np.arange(start,start+n))
    assert d["trace"].shape==(n,9,16,26,18) and d["history"].shape==(n,4,9)
    assert d["cal_traces"].shape==(n,2,3,8,26,18) and d["contacts"].shape==(n,9,16,3)
    assert all(np.isfinite(x).all() for x in d.values())
    CHECK(d["contacts"].mean((0,1,2)),receipt["contact"])
    for i,seed in enumerate(d["seed"]):
        profiles,order=draws(seed)
        CHECK(profiles,d["profiles"][i])
        CHECK(order,d["order"][i])
    return d,receipt


def outcomes(e,d):
    full=d["trace"]
    cal=d["cal_traces"]
    for stream,levels in [(full,DRIVE),(cal,DRIVE[CAL])]:
        actions=np.where(levels[:,None]*np.arange(1,27)<=4.45+1.e-12,levels[:,None],0.)
        CHECK(stream[...,-1],np.broadcast_to(actions,stream.shape[:-1]))
        same(np.linalg.norm(stream[...,9:17].reshape(-1,4),axis=1),1.)
    same((full[...,-1]**2).sum(3),d["effort"])
    poses=full[...,3:9].reshape(*full.shape[:4],2,3)
    out=invalid(e,poses).any((-1,-2))
    CHECK(out,d["violation"])
    delta=poses[..., -1,1,:]-d["history"][:,None,None,-1,6:9]
    dist=np.sqrt(np.square(delta[...,None,:]-GOALS[:,None]*[1.,0.,0.]).sum(-1))
    same(dist,d["distance"])
    success=(dist<.05)&~out[...,None]
    CHECK(success,d["success"])
    contacts=d["contacts"]
    struck=contacts[...,0]
    cpos=cal[...,3:9].reshape(*cal.shape[:5],2,3)
    gap=np.linalg.norm(cpos[...,0,:2]-cpos[...,1,:2],axis=-1)
    parked=[]
    for k in range(2):
        rest=d["cal_history"][:,k,-1,3:].reshape(-1,2,3)[:,1-k]
        diff=cpos[:,k,...,1-k,:]-rest[:,None,None,None,:]
        parked.append(np.linalg.norm(diff,axis=-1).max(3))
    check=poses[:,:,:,-1,1,0]-d["history"][:,None,None,-1,6]
    return dict(shot_count=out.size,label_count=success.size,violations=int(out.sum()),
                collision=int(struck.sum()),near_robot=int(contacts[...,2].sum()),
                far_robot=int(contacts[...,1].sum()),successful_goals=int(success.sum()),
                successful_without_impact=int(success[~struck].sum()),
                successful_without_near_robot=int(success[~contacts[...,2]].sum()),
                impact_count_by_speed=struck.sum((0,1)).tolist(),
                no_impact_forward_mm=summary(check[~struck]*1000) if (~struck).any() else None,
                calibration_shots=int(np.prod(cal.shape[:4])),
                calibration_min_center_separation_mm=1000*gap.min(),
                parked_max_motion_mm=summary(np.asarray(parked)*1000),
                calibration_violation=int(invalid(e,cpos).any((-1,-2)).sum()))


def trajectory(e,snapshot,speed,profile,start,capture):
    configure(e,profile)
    reset(e,snapshot)
    CHECK(sense(e),start)
    m,r=e.model,e.data
    p0,p1=(m.geom(f"object{i}").id for i in (0,1))
    table=m.geom("table0").id
    robot={g for g in range(m.ngeom) if m.body(m.geom(g).bodyid[0]).name.startswith("robot0:")}
    assert len(robot)>0
    mu=np.array([profile[0][0],profile[1][0]])
    CHECK(m.geom_friction[[p0,p1],0],mu)
    CHECK(m.body_mass[m.geom_bodyid[[p0,p1]]],np.asarray(profile)[:,1])
    for k in (0,1):
        table_pairs=[c for c in r.contact if set(c.geom)=={table,(p0,p1)[k]}]
        assert table_pairs
        same(table_pairs[0].friction[:2],mu[k])
    trace=[]
    impulse=np.zeros(3)
    first=np.full(3,-1)
    force=np.zeros(6)
    count=0
    continuous=np.empty((520,2,3))
    for i in range(26):
        u=speed if speed*(i+1)<=4.45+1.e-12 else 0.
        act=np.array([u,0.,0.,0.])
        e._set_action(act)
        if capture:
            for _ in range(20):
                mj.mj_step(m,r)
                continuous[count]=r.qpos[-14:].reshape(2,7)[:,:3]
                for j,(g,h) in enumerate(r.contact.geom):
                    if (g==p0 and h==p1) or (g==p1 and h==p0):
                        flag=0
                    elif (g==p1 and h in robot) or (h==p1 and g in robot):
                        flag=1
                    elif (g==p0 and h in robot) or (h==p0 and g in robot):
                        flag=2
                    else:
                        continue
                    mj.mj_contactForce(m,r,j,force)
                    first[flag]=count if first[flag]<0 else first[flag]
                    impulse[flag]+=force[0]*m.opt.timestep
                count+=1
        else:
            mj.mj_step(m,r,nstep=20)
        e._step_callback()
        pos=np.r_[r.site("robot0:grip").xpos,r.qpos[-14:-11],r.qpos[-7:-4]]
        trace.append(np.r_[pos,r.body("object0").xquat,r.body("object1").xquat,u])
    visit=bool(invalid(e,continuous).any()) if capture else False
    return np.array(trace),first,impulse,visit


def replay(e,d,split):
    rng=np.random.default_rng(SPLITS[split][2])
    rows=[]
    rotations=[]
    linear=[]
    penetrations=[]
    cal_replays=[]
    for i,seed in enumerate(d["seed"]):
        for active in (1,0):
            s,h=fixture(e,seed,active)
            CHECK(s,d["cal_state"][i,active])
            CHECK(h,d["cal_history"][i,active])
            k,g=rng.integers([3,8])
            profile=np.array([[.1,2.],[.1,2.]])
            profile[active]=d["profiles"][i,active,k]
            trace,_,_,_=trajectory(e,s,DRIVE[CAL[g]],profile,h[-1],False)
            CHECK(trace,d["cal_traces"][i,active,k,g])
            cal_replays.append([int(seed),active,int(k),int(g)])
        s,h=fixture(e,seed)
        CHECK(s,d["state"][i])
        CHECK(h,d["history"][i])
        velocities=e.data.qvel[-12:].reshape(2,6).copy()
        rotations.append(np.linalg.norm(velocities[:,3:],axis=1))
        linear.append(np.linalg.norm(velocities[:,:3],axis=1))
        penetrations.extend([-c.dist for c in e.data.contact if e.model.geom("table0").id in c.geom])
        for j in reversed(range(9)):
            k=int((seed+3*j+rng.integers(1,16))%16)
            assert k!=(seed+3*j)%16
            profile=[d["profiles"][i,0,j//3],d["profiles"][i,1,j%3]]
            trace,first,impulse,visit=trajectory(e,s,DRIVE[k],profile,h[-1],True)
            CHECK(trace,d["trace"][i,j,k])
            CHECK(first>=0,d["contacts"][i,j,k])
            rows.append((int(seed),j,k,*first.tolist(),*impulse.tolist(),visit,bool(d["violation"][i,j,k])))
        if (i+1)%12==0:
            print(split,i+1,flush=True)
    a=np.array(rows)
    impact=a[:,3]>=0
    events=a[impact]
    assert len(np.unique(a[:,:3],axis=0))==len(a)
    return dict(joint_replays=len(rows),single_replays=len(cal_replays),contacts=int(impact.sum()),
                robot_to_far=int(np.count_nonzero(a[:,4]>=0)),
                missing_near_or_out_of_order=int(np.count_nonzero((events[:,5]<0)|(events[:,5]>=events[:,3]))),
                nonpositive_impulses=int(np.count_nonzero(events[:,6]<=0)),
                impact_impulse_Ns=summary(events[:,6]),impact_substep=summary(events[:,3]),
                substep_violations=int(a[:,9].sum()),substep_disagreement=int(np.count_nonzero(a[:,9]!=a[:,10])),
                initial_angular_rad_s=[summary(z) for z in np.asarray(rotations).T],
                initial_linear_mm_s=[summary(z*1000) for z in np.asarray(linear).T],
                table_contact_depth_mm=summary(np.array(penetrations)*1000),
                id_digest=hashlib.sha256(a[:,:3].astype("<i8").tobytes()).hexdigest(),
                calibration_digest=hashlib.sha256(np.asarray(cal_replays,dtype="<i8").tobytes()).hexdigest())


def save(key,record):
    dest=OUT/f"collision_audit_{key}.json"
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(record))
    else:
        with dest.open("x") as handle:
            json.dump(record,handle,allow_nan=False,indent=2)


def audit(split):
    e=fork()
    try:
        d,receipt=read(split)
        results=outcomes(e,d)
        print(split,results,flush=True)
        h=d["history"]
        checkpoints=dict(gripper=motion(h[...,:3]), near=motion(h[...,3:6]), far=motion(h[...,6:9]),
                         grip_to_near_mm=summary(1000*(h[:,-1,3]-h[:,-1,0])),
                         near_to_far_mm=summary(1000*(h[:,-1,6]-h[:,-1,3])),
                         calibration=[motion(d["cal_history"][:,i,:,3+3*i:6+3*i]) for i in range(2)])
        trace=replay(e,d,split)
        print(split,trace,flush=True)
        record=dict(audit=digest(__file__),plan=digest(OUT/"collision_audit_plan.md"),
                    code=receipt["source"],bank=receipt["bank"],scene=digest(e.fullpath),
                    versions=[gym.__version__,robotics.__version__,mj.__version__,np.__version__],
                    replay=trace,fixtures=checkpoints,outcomes=results,
                    zero_commands=digest(OUT/f"collision_audit_idle_{split}.json"))
        save(split,record)
    finally:
        e.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["idle","train","dev","single"])
    args=parser.parse_args()
    if args.mode=="idle":
        e=fork()
        try:
            for split,(start,n,_) in SPLITS.items():
                save("idle_"+split,idle_audit(e,start,n))
        finally:
            e.close()
    elif args.mode=="single":
        save("single",singles())
    else:
        audit(args.mode)


if __name__=="__main__":
    main()
