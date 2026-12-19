"""Replay calibrations in MuJoCo, writing only measured codes to the scorer."""
import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage
from scripts.evaluate import fetch_turn as S
from scripts.aggregate_results import fetch_turn as T


def estimate(rgb,fovy):
    lo,hi = rgb.min(2),rgb.max(2)
    regions,_ = ndimage.label((lo>=69)&(hi<=75)&(hi==lo))
    counts = np.bincount(regions.ravel())
    counts[0] = 0
    if counts.max()<80:
        return 15,None,int(counts.max())
    v,u = np.nonzero(regions==counts.argmax())
    d = .42
    f = 120/np.tan(np.deg2rad(fovy/2))
    c,s = np.cos(np.deg2rad(53)),np.sin(np.deg2rad(53))
    h = (d*s-.02)/(f*s+(v+.5-120)*c)
    x = -d*c+h*(f*c-(v+.5-120)*s)
    y = -(u+.5-160)*h
    z = (x-x.mean())+1j*(y-y.mean())
    angle = float(np.rad2deg(np.angle(-np.mean(z**4)))/4.)
    code = int(np.clip(round(angle/7.5)+7,0,14))
    return code,angle,int(counts.max())


def render():
    target = T.OUT/"camera.json"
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
    records = []
    started = perf_counter()
    fovy = e.model.vis.global_.fovy
    with mj.Renderer(e.model,240,320) as r:
        for i,seed in enumerate(bank["seed"]):
            p = S.parameters(int(seed))
            for face in (0,1):
                e,state,h = S.setup(p,face)
                np.testing.assert_array_equal(state,bank["state"][i,face])
                for w in range(18):
                    S.set_world(e,p,state,h,w)
                    for j,t in enumerate(np.flatnonzero(p["order"]//8==face)):
                        command = int(p["order"][t])
                        trace = S.execute(e,state,16+command%8)
                        np.testing.assert_array_equal(trace,bank["traces"][i,face,w,16+j])
                        r.update_scene(e.data,camera=c,scene_option=options)
                        for g in r.scene.geoms[:r.scene.ngeom]:
                            if g.objtype==mj.mjtObj.mjOBJ_GEOM and e.model.geom_bodyid[g.objid]==e.model.body("robot0:mocap").id:
                                g.rgba[3] = 0.
                        frame = r.render()
                        digest.update(frame.tobytes())
                        code,angle,size = estimate(frame,fovy)
                        records.append([i,w,int(t),16*command+code,angle,size])
                        if i==0 and w in [0,4,8,9,13,17]:
                            Image.fromarray(frame).save(T.WORK/f"rgb_{w}_{t}.png")
            print(i+1,len(records),round(perf_counter()-started,2),flush=True)
    assert len(records)==6912
    with target.open("x") as f:
        json.dump(dict(frames=digest.hexdigest(),seconds=perf_counter()-started,measurements=records,
                       fovy=float(fovy),generator=T.sha(S.__file__),source=T.sha(__file__),
                       plan=T.sha(T.OUT/"camera.md"),dev=T.sha(T.OUT/"dev.json")),f,allow_nan=False)


if __name__=="__main__":
    render()
