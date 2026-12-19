"""Interleaved faces and one feedback opportunity on a FetchPush carton."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import sys

import gymnasium as gym
import numpy as np
from scripts.evaluate import physical_fetch_launch as L

mj = L.mj
OUT = L.ROOT / "runs/fetch_turn_20261214"
WORK = L.ROOT / "build/fetch_turn"
WORLDS = list(product((0,1), (-1,0,1), (-1,0,1)))
RATIOS = [-.38, -.13, .13, .38]
PROBES = list(product((.3,.55), RATIOS))
SUFFIXES = list(product((.26,.62), (-.52,.52)))
SPLITS = dict(train=range(62100,62196),dev=range(62300,62348))
ENV = None


def menu():
    def stroke(length,total,speed,slope):
        x = np.clip(total-speed*np.arange(length),0.,speed)
        return np.column_stack((-x,x*slope,np.zeros((length,2))))
    probes = [stroke(20,3.6,v,r) for v,r in PROBES]
    delivery = [np.vstack((stroke(6,2.4,.4,u),stroke(14,1.6,v,r)))
                for u in RATIOS for v,r in SUFFIXES]
    return np.stack(delivery+probes)


ACTIONS = menu()


def parameters(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.concatenate([rng.permutation(8)[:4]+8*j for j in range(2)]))
    return dict(seed=seed,order=order,mass=rng.uniform(.22,.34),
                mu=np.array([rng.uniform(.20,.45),rng.uniform(.55,.90)]),
                offset=np.array([-.095,0])+rng.uniform(-.002,.002,2))


def setup(p,face):
    global ENV
    if ENV is None:
        ENV = gym.make("FetchPush-v4").unwrapped
    e = ENV
    m = e.model
    cube = m.body("object0")
    cube.mass[0] = p["mass"]
    cube.ipos[:] = 0.
    cube.iquat[:] = [1,0,0,0]
    m.body_sameframe[cube.id] = 0
    cube.inertia[:] = cube.mass[0]*.05**2/6
    m.geom(m.body("table0").geomadr[0]).friction[0] = m.geom("object0").friction[0] = 1.
    mj.mj_setConst(m,e.data)
    e.reset(seed=int(p["seed"]))
    xy = e.initial_gripper_xpos[:2]+p["offset"]
    q = e.data.joint("object0:joint")
    q.qpos[:] = [*xy,.425,np.cos(face*np.pi/4),0,0,np.sin(face*np.pi/4)]
    q.qvel[:] = 0.
    mj.mj_forward(m,e.data)
    history = np.array([e.step(np.zeros(4))[0]["observation"] for _ in range(6)])[2:]
    return e,L.snapshot(e),history


def set_world(e,p,state,history,world):
    f,x,y = WORLDS[world]
    d = np.array([x,y,0])*.015
    sides = np.array([.020,.020,.048])
    identity = np.eye(3)
    inertia = (.30*.05**2/6*identity+.70*np.diag((sides@sides-sides**2)/12)
               +.21*((d@d)*identity-np.outer(d,d)))*p["mass"]
    diag,rot = np.linalg.eigh(inertia)
    rot[:,2] = np.cross(rot[:,0],rot[:,1])
    m = e.model
    b = m.body("object0")
    b.ipos[:] = .7*d
    b.inertia[:] = diag
    mj.mju_mat2Quat(b.iquat,rot.flatten())
    m.geom("object0").friction[0] = .1
    m.geom(m.body("table0").geomadr[0]).friction[0] = p["mu"][f]
    mj.mj_setConst(m,e.data)
    L.restore(e,state)
    np.testing.assert_array_equal(e._get_obs()["observation"],history[-1])
    obj = e.data.body("object0")
    r = obj.xmat.reshape(3,3)
    np.testing.assert_allclose(obj.xipos-obj.xpos,r@b.ipos,atol=1e-14)
    axes = r.T@obj.ximat.reshape(3,3)
    np.testing.assert_allclose(axes@np.diag(diag)@axes.T,inertia,atol=1e-14)


def execute(e,state,j):
    L.restore(e,state)
    obj = e.data.body("object0")
    trace = np.empty((20,15))
    for i,a in enumerate(ACTIONS[j]):
        trace[i,:6] = e.step(a)[0]["observation"][:6]
        trace[i,6:] = obj.xmat
    return trace


def fixture(seed):
    p = parameters(seed)
    states,history,bank = [],[],[]
    for face in range(2):
        e,state,h = setup(p,face)
        history.append(h)
        states.append(state)
        ids = p["order"][p["order"]//8==face]%8
        menu_ids = np.r_[np.arange(16),16+ids]
        rows = []
        for i in range(len(WORLDS)):
            set_world(e,p,state,h,i)
            traces = np.stack([execute(e,state,j) for j in menu_ids])
            prefix = traces[:16,:6].reshape(4,4,6,-1)
            assert (prefix==prefix[:,:1]).all()
            j = (seed+i+7*face)%16
            np.testing.assert_array_equal(traces[j],execute(e,state,j))
            rows.append(traces)
        bank.append(rows)
    table = e.model.body("table0")
    return dict(**p,history=np.array(history),state=np.array(states),traces=np.array(bank),
                table=table.pos.copy(),half=e.model.geom(table.geomadr[0]).size.copy())


def generate(split,workers):
    path = WORK/f"{split}.npz"
    stamp = OUT/f"{split}.json"
    if path.exists() or stamp.exists():
        raise FileExistsError(split)
    start = perf_counter()
    paths = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed,row in zip(SPLITS[split],pool.map(fixture,SPLITS[split])):
            dest = WORK/f"fixture_{seed}.npz"
            np.savez(dest,**row)
            paths.append(dest)
            if len(paths)%4==0:
                print(split,len(paths),round(perf_counter()-start,2),flush=True)
    data = L.stack([dict(np.load(x)) for x in paths])
    assert all(np.isfinite(v).all() for v in data.values())
    with path.open("xb") as f:
        np.savez(f,**data,actions=ACTIONS)
    with stamp.open("x") as f:
        json.dump(dict(sha256=L.sha(path),source=L.sha(__file__),base=L.sha(L.__file__),
                       protocol=L.sha(OUT/"protocol.md"), seconds=perf_counter()-start,
                       workers=workers, families=len(paths), launches=len(paths)*18*40,
                       replays=len(paths)*18*2, mujoco=mj.__version__,gym=gym.__version__,
                       seeds=list(SPLITS[split])),f,indent=2)


if __name__=="__main__":
    for split in sys.argv[2:]:
        generate(split,int(sys.argv[1]))
