"""Development-only launch geometry calibration for an unmarked split surface."""
import numpy as np
from scripts.evaluate import physical_fetch_patches as P
L = P.L
OUT = L.ROOT/'runs/slide_next_20261214'
BUILD = L.ROOT/'build/slide_next_20261214'


def set_track(e, origin, coeff, threshold):
    e.model.geom("object0").friction[0] = .02
    table = e.model.geom(e.model.body("table0").geomadr[0]).friction
    xy = e.data.joint("object0:joint").qpos[:2]
    def apply(action):
        for _ in range(e.n_substeps):
            region = 0 if xy[0] < origin[0] + threshold else 1 + int(xy[1] >= origin[1])
            table[0] = coeff[region]
            L.mj.mj_step(e.model, e.data)
    e._mujoco_step = apply
    table[0] = coeff[0]


def launch(e, start, state, coeff, action, threshold=.095):
    set_track(e, start[3:5], coeff, threshold)
    L.restore(e, state)
    np.testing.assert_array_equal(L.sensor(e), start)
    trace = []
    for dx, dy in action:
        obs = e.step(np.array([dx, dy, 0., 0.]))[0]['observation']
        trace.append([*obs[:6], *obs[11:14]])
    trace = np.asarray(trace)
    pos = trace[:, 3:6]
    body = e.model.body("table0")
    half = e.model.geom(body.geomadr[0]).size[:2]
    violation = (abs(pos[:, :2]-body.pos[:2])>half).any() or np.min(pos[:, 2]) < .39
    return trace, bool(violation)


def command(speed, steering):
    dx = np.minimum(np.maximum(4.45-speed*np.arange(26), 0), speed)
    return np.stack((dx, dx*steering), axis=1)


if __name__ == '__main__':
    e, row = P.setup(74021)
    start = row['history'][-1]
    poses = []
    for angle in (0., .025, .05, .08, .12, .17, .2, .28, -.05, -.12):
        for speed in (.45,.6,.75,.9):
            profile = []
            for mu in (.035,.125,.225):
                tr, bad = launch(e,start,row['state'],(.09,mu,mu),command(speed,angle))
                d = np.round((tr[:,3:5]-start[3:5])*1000,1)
                profile.append([*d[5],*d[-1],int(bad)])
                poses.append(tr)
            print(angle, speed, np.asarray(profile).tolist())
    with (BUILD/'pilot.npy').open('xb') as f:
        np.save(f,np.array(poses))
