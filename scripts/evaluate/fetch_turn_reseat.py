"""Perturb each calibration fixture while preserving every delivery branch."""
import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.evaluate import fetch_turn_camera as C

T,S = C.T,C.S


def run():
    target = T.OUT/"reseat.json"
    if target.exists():
        raise FileExistsError(target)
    bank = T.read("dev")
    mj = S.mj
    e,_,_ = S.setup(S.parameters(int(bank["seed"][0])),0)
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.lookat[:] = [1.16,.75,.43]
    c.azimuth,c.elevation,c.distance = 0.,-53.,.42
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    digest = hashlib.sha256()
    records,tokens,offsets,poses = [],[],[],[]
    started = perf_counter()
    fovy = e.model.vis.global_.fovy
    with mj.Renderer(e.model,240,320) as r:
        for i,seed in enumerate(bank["seed"]):
            seed = int(seed)
            jitter = np.random.default_rng(970000+seed).uniform(-.006,.006,(8,2))
            offsets.append(jitter)
            rows = []
            for t,a in enumerate(bank["order"][i]):
                p = S.parameters(seed)
                command = int(a)
                face = command//8
                p["offset"] += jitter[t]
                e,state,h = S.setup(p,face)
                assert np.max(np.abs(h[-1,3:5]-bank["history"][i,face,-1,3:5]-jitter[t]))<1e-6
                worlds = []
                for w in range(18):
                    S.set_world(e,p,state,h,w)
                    trace = S.execute(e,state,16+command%8)
                    if t==i%8:
                        np.testing.assert_array_equal(trace,S.execute(e,state,16+command%8))
                    worlds.append(trace)
                    r.update_scene(e.data,camera=c,scene_option=options)
                    for g in r.scene.geoms[:r.scene.ngeom]:
                        if g.objtype==mj.mjtObj.mjOBJ_GEOM and e.model.geom_bodyid[g.objid]==e.model.body("robot0:mocap").id:
                            g.rgba[3] = 0.
                    frame = r.render()
                    digest.update(frame.tobytes())
                    code,angle,size = C.estimate(frame,fovy)
                    records.append([i,w,t,16*command+code,angle,size])
                    if i==0 and w in [0,4,8,9,13,17]:
                        Image.fromarray(frame).save(T.WORK/f"jitter_{w}_{t}.png")
                    end = trace[-1]
                    yaw = (np.degrees(np.arctan2(end[9],end[6]))-90*face+180)%360-180
                    outside = (np.abs(trace[:,3:5]-bank["table"][i,:2])>bank["half"][i,:2]).any()
                    invalid = bool(outside or trace[:,5].min()<.39 or end[14]<np.cos(np.deg2rad(10)))
                    digit = 15 if invalid else int(np.clip(round(yaw/7.5)+7,0,14))
                    tokens.append([i,w,t,16*command+digit,float(yaw),invalid])
                rows.append(worlds)
            poses.append(rows)
            print(i+1,len(records),round(perf_counter()-started,2),flush=True)
    assert len(records)==6912
    path = T.WORK/"reseat.npz"
    with path.open("xb") as f:
        np.savez(f,trace=np.array(poses),jitter=np.array(offsets))
    with target.open("x") as f:
        json.dump(dict(frames=digest.hexdigest(),seconds=perf_counter()-started,measurements=records,
                       direct=tokens,jitter=np.array(offsets).tolist(),traces=T.sha(path),
                       fovy=float(fovy),generator=T.sha(S.__file__),source=T.sha(__file__),
                       sensor=T.sha(C.__file__),plan=T.sha(T.OUT/"reseat.md"),dev=T.sha(T.OUT/"dev.json")),f,allow_nan=False)


if __name__=="__main__":
    run()
