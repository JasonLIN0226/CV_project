"""Replay an independent sample of the archived Fetch pair and solo physics."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import mujoco as mj

from scripts.evaluate import fetch_pairing as pairing

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fetch_pairing_20261214'
WORK = ROOT / 'build/fetch_pairing'
STATE = mj.mjtState.mjSTATE_INTEGRATION
equal = np.testing.assert_array_equal


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summaries(x):
    x = np.asarray(x)
    return dict(n=int(x.size), minimum=float(x.min()), median=float(np.median(x)), maximum=float(x.max()))


def load(split, seeds):
    path = WORK / (split+'.npz')
    meta = json.loads((OUT / (split+'.json')).read_text())
    assert meta['sha256'] == digest(path) and meta['mujoco'] == mj.__version__
    for key, src in [('source',pairing),('base',pairing.M),('launcher',pairing.L)]:
        assert meta[key] == digest(src.__file__)
    with np.load(path,allow_pickle=False) as z:
        a = {key:z[key] for key in z.files}
    equal(a['seed'],list(seeds))
    assert all(np.isfinite(x).all() for x in a.values())
    return a, meta['sha256']


def exited(x,m):
    x = np.asarray(x)
    return (((abs(x[...,:2]-m.body('table0').pos[:2])>m.geom('table0').size[:2]).any(-1))
             | (x[...,2] < .39))


def inventory(a,m):
    n = len(a['seed'])
    joint, solo = a['trace'], a['probe']
    assert joint.shape == (n,8,8,26,18) and solo.shape == (n,2,8,26,18)
    for row, seed in enumerate(a['seed']):
        rng = np.random.default_rng(seed+140633)
        equal(a['profiles'][row],np.exp(rng.uniform(np.log([.032,.75]),np.log([.22,3.5]),(2,8,2))))
    for trace, speed, count in [(joint,.85,5),(solo,.65,6)]:
        equal(trace[...,17],np.broadcast_to(np.r_[np.full(count,speed),np.zeros(26-count)],trace.shape[:-1]))
        np.testing.assert_allclose(np.linalg.norm(trace[...,9:17].reshape(-1,4),axis=1),1.,atol=1e-10,rtol=0.)
    equal((joint[...,17]**2).sum(-1),a['effort'])
    equal(joint[...,-1,6:9]-a['history'][:,None,None,-1,6:9],a['delta'])
    equal(exited(joint[...,3:9].reshape(n,8,8,26,2,3),m).any((-2,-1)),a['violation'])
    for k in (0,1):
        cols = slice(3+3*k,6+3*k)
        pos = solo[:,k,...,cols]
        equal(pos[:,:,-1]-a['probe_start'][:,k,None,-1,cols],a['probe_delta'][:,k])
        equal(exited(pos,m).any(-1),a['probe_exit'][:,k])
    gap = np.linalg.norm(a['delta']-[.150,0,0],axis=-1)
    ok = (gap<.020) & ~a['violation'] & a['contact'][...,0]
    drift = np.linalg.norm(joint[...,-1,6:9]-joint[...,-2,6:9],axis=-1)
    return dict(fixtures=n,paired=n*64,solo=n*16,contacts=a['contact'].sum((0,1,2)).tolist(),
                paired_violations=int(a['violation'].sum()),solo_violations=int(a['probe_exit'].sum()),
                eligible=int((~a['violation'] & a['contact'][...,0]).sum()), target_150mm=int(ok.sum()),
                last_step_mm=summaries(1000*drift),hit_last_step_mm=summaries(1000*drift[ok]),
                hit_motion_above_1mm=int((drift[ok]>.001).sum()),hit_motion_above_2mm=int((drift[ok]>.002).sum()))


def change(env,profiles):
    model = env.model
    for i,(mu,mass) in enumerate(profiles):
        body = model.body(f'object{i}')
        model.geom(f'object{i}').friction[0] = mu
        body.mass[0] = mass
        body.inertia[:] = env.base_inertia[i] * mass / 2.
    mj.mj_setConst(model,env.data)


def sensor(data):
    return np.concatenate((data.site('robot0:grip').xpos,data.body('object0').xpos,data.body('object1').xpos))


def setup(env, seed, active):
    m,d = env.model,env.data
    change(env,[(.1,2.),(.1,2.)])
    env.reset(seed=int(seed))
    x,y,_ = env.initial_gripper_xpos
    rng = np.random.default_rng(seed)
    origin = np.array([x+.095+rng.uniform(-.002,.002),y+rng.uniform(-.001,.001),.420])
    for k in (0,1):
        shift = [.20*k,0.,0.] if active is None else ([0.,0.,0.] if k==active else [.15,.28,0.])
        joint = d.joint(f'object{k}:joint')
        joint.qpos[:] = np.r_[origin+shift,1.,0.,0.,0.]
        joint.qvel[:] = 0
    mj.mj_forward(m,d)
    frames = []
    for _ in range(6):
        env.step(np.zeros(4))
        frames.append(sensor(d))
    state = np.empty(mj.mj_stateSize(m,STATE))
    mj.mj_getState(m,d,state,STATE)
    return state, np.stack(frames[2:])


def replay(env, state, start, profiles, active):
    change(env, profiles)
    m,d = env.model,env.data
    mj.mj_setState(m,d,state,STATE)
    mj.mj_forward(m,d)
    equal(sensor(d),start)
    pucks = [m.geom(f'object{k}').id for k in (0,1)]
    finger = {m.geom(f'robot0:{side}_gripper_finger_link').id for side in ('l','r')}
    table = m.geom('table0').id
    speed, ticks = (.85,5) if active is None else (.65,6)
    trace, counts = [], Counter()
    impulses = np.zeros((2,3))
    work = np.zeros(6)
    peak_z = 0.
    dt = m.opt.timestep
    for t in range(26):
        action = speed if t<ticks else 0.
        env._set_action(np.array([action,0.,0.,0.]))
        for _ in range(env.n_substeps):
            mj.mj_step(m,d)
            for j, (a,b) in enumerate(d.contact.geom):
                if a not in pucks and b not in pucks:
                    continue
                if table in (a,b):
                    continue
                mj.mj_contactForce(m,d,j,work)
                if work[0] <= 0.:
                    continue
                pair = {a,b}
                if pair == set(pucks):
                    counts['puck_puck'] += 1
                    continue
                assert pair & finger, (m.geom(a).name,m.geom(b).name)
                k = int(pucks[1] in pair)
                counts[f'finger_{k}'] += 1
                axis = d.contact[j].frame.reshape(3,3)
                impulses[k] += dt * (axis.T @ work[:3]) * (1 if b==pucks[k] else -1)
        env._step_callback()
        equal(sensor(d)[:3],env._get_obs()['observation'][:3])
        trace.append(np.r_[sensor(d),d.body('object0').xquat,d.body('object1').xquat,action])
        peak_z = max(peak_z,trace[-1][5],trace[-1][8])
    assert not d.warning.number.any()
    index = 1 if active is None else active
    velocity = float(np.linalg.norm(d.joint(f'object{index}:joint').qvel[:3]))
    return np.array(trace), counts, impulses, velocity, float(peak_z)


def main():
    dst = OUT/'physics_audit.json'
    if dst.exists():
        raise FileExistsError(dst)
    begin = time.monotonic()
    env = pairing.M.env()
    assert env.n_substeps == 20 and env.model.opt.timestep == .002
    assert env.model.geom('table0').friction[0]==.02
    equal(env.model.body_mass[env.ids],[2.,2.])
    result = dict(source=digest(__file__), collector=digest(pairing.__file__),
                  grades_source=digest(ROOT/'scripts/evaluate/fetch_pairing_grades.py'),
                  mujoco=mj.__version__, control_seconds=.04, shot_ticks=26,
                  contact_order=['puck_puck','robot_far','robot_near'])
    for split, seeds in [('train',range(71200,71328)),('dev',range(71600,71664))]:
        a, source = load(split,seeds)
        result[split] = dict(sha256=source,**inventory(a,env.model))
    rows = []
    try:
        for r, seed in enumerate(a['seed']):
            i,j = divmod(r,8)
            k,p = r%2,(r//2)%8
            state, h = setup(env,seed,None)
            equal(state,a['state'][r])
            equal(h,a['history'][r])
            trace,hits,_,velocity,z = replay(env,state,h[-1],a['profiles'][r,[0,1],[i,j]],None)
            equal(trace,a['trace'][r,i,j])
            equal([hits[key]>0 for key in ('puck_puck','finger_1','finger_0')],a['contact'][r,i,j])
            assert hits['puck_puck'] and hits['finger_0'] and not hits['finger_1']
            state, h = setup(env,seed,k)
            equal(h,a['probe_start'][r,k])
            profiles = np.array([[.1,2.],[.1,2.]])
            profiles[k] = a['profiles'][r,k,p]
            trace,probe,force,vsolo,zsolo = replay(env,state,h[-1],profiles,k)
            equal(trace,a['probe'][r,k,p])
            assert set(probe)=={f'finger_{k}'}
            err = float(abs(force[k]-a['probe_impulse'][r,k,p]).max())
            assert err < 1.e-12
            rows.append(dict(seed=int(seed),candidate=[i,j],solo=[k,p],pair_force_contacts=dict(hits),
                             solo_force_contacts=dict(probe),impulse_max_error=err,final_speed_m_s=velocity,
                             solo_final_speed_m_s=vsolo,peak_z_m=z,solo_peak_z_m=zsolo))
    finally:
        env.close()
    result.update(replays=rows, exact_pair_traces=len(rows), exact_solo_traces=len(rows),
                  exact_recent_windows=2*len(rows), exact_delivery_states=len(rows),
                  max_solo_impulse_error=max(x['impulse_max_error'] for x in rows),
                  final_speed_m_s=summaries([x['final_speed_m_s'] for x in rows]),
                  elapsed_seconds=time.monotonic()-begin, limitations=[
                      'Nominal positioning observations are shared before substituting the selected materials.',
                      'Positions and integrated gripper contact forces are simulator channels.',
                      'The endpoint is measured at 1.04 seconds. Rest at the target is not established.',
                      'The replay sample covers one pairing and one solo probe per development fixture.',
                      'Grade generation shares the physical procedure, but only train and dev were inspected.'])
    with dst.open('x') as file:
        json.dump(result,file,indent=2,allow_nan=False)
        file.write('\n')
    print({k:v for k,v in result.items() if k!='replays'})


if __name__=='__main__':
    main()
