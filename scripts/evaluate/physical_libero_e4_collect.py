"""E4 execution of additional interrupted contact trials in matched LIBERO resets."""
import argparse
from pathlib import Path
import json
import random
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_reactive as restore
from scripts.evaluate import physical_libero_camera_score as camera

PROBES = ((0,24),(1,24),(2,24),(0,2),(1,6),(2,10),(0,14),(1,18),
          (2,4),(0,8),(1,12),(2,16),(0,20))
CONDITIONS = (0,5,10)
OUT = f.OUT/"e4"
CACHE = restore.WORK/"e4"


def duration(n):
    return sum(16+t for _, t in PROBES[:3+n])


def check_record(session, obs, sibling, j, t):
    if obs != sibling["probes"][j]["signals"][t]:
        raise ValueError("Different command or gripper position")
    x, y, z = session.data.xpos[session.pid]
    if not (abs(x) <= .5 and abs(y) <= .6 and z >= .85):
        raise ValueError("Plate outside limits")


def generate(session, renderer, options, seed):
    start = time.monotonic()
    originals, _ = camera.read(seed)
    record = restore.q.load(seed,restore.WORK/"f1")
    session.coefficients(.95)
    np.random.seed(seed)
    random.seed(seed)
    session.env.seed(seed)
    session.env.env.reset()
    session.env.sim.forward()
    with np.load(restore.WORK/f"rgb_saved/seed_{seed}.npz", allow_pickle=False) as src:
        np.testing.assert_array_equal(session.model.body_pos, src["body_pos"])
        np.testing.assert_array_equal(session.model.body_quat, src["body_quat"])
    with np.load(restore.WORK/f"f1/seed_{seed}.npz", allow_pickle=False) as z:
        anchor = z["anchor"], z["grip"]
    images, contact = [], []
    before = session.count
    for i, sibling in enumerate(record["siblings"]):
        session.coefficients(sibling["mu"])
        clips, counts = [], []
        session.restore(anchor)
        renderer.update_scene(session.data, camera="agentview", scene_option=options)
        np.testing.assert_array_equal(renderer.render(), originals[i,0])
        for p, steps in PROBES[3:]:
            session.restore(anchor)
            height = f.PROBES[p]
            hits = 0
            for t in range(16+steps):
                point, cap = ((.072, 0., height), .70) if t < 16 else ((.09, .268, height), .95)
                u = f.control(session.obs["robot0_eef_pos"], point, cap)
                if session.step(u):
                    raise ValueError("Early native success")
                check_record(session, f.evidence(session.obs,u), sibling, p, t)
                hits += session.contact()
                if t in (15, 15+steps):
                    renderer.update_scene(session.data, camera="agentview", scene_option=options)
                    clips.append(renderer.render().copy())
                    if t == 15:
                        np.testing.assert_array_equal(clips[-1], originals[i,1+2*p])
            counts.append(hits)
        images.append(clips)
        contact.append(counts)
    arr = np.array(images)
    calls = session.count-before
    if arr.shape != (3,20,128,128,3) or arr.dtype != np.uint8 or calls != 3*(duration(10)-duration(0)):
        raise ValueError("Camera or step count mismatch")
    path = CACHE/f"seed_{seed}.npz"
    with path.open("xb") as dst:
        np.savez_compressed(dst, rgb=arr)
    info = dict(family=seed, calls=calls, contacts=contact, trials=PROBES[3:], elapsed=time.monotonic()-start,
                script=f.sha(Path(__file__)), images=f.sha(path), protocol=f.sha(OUT/"protocol.md"),
                camera=f.sha(f.OUT/f"rgb_saved/seed_{seed}.json"), family_data=f.sha(f.OUT/f"families/seed_{seed}.json"))
    with (OUT/"trials"/f"seed_{seed}.json").open("x") as dst:
        dst.write(json.dumps(info, allow_nan=False)+"\n")
    print(seed, calls, round(info["elapsed"],2), np.count_nonzero(contact))


def main():
    import mujoco as mj
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, choices=(0,1), required=True)
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True)
    (OUT/"trials").mkdir(exist_ok=True)
    session = f.Session()
    renderer = mj.Renderer(session.model, height=128, width=128)
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[1] = 1
    try:
        for seed in (*f.FIT, *f.VAL)[args.part::2]:
            if not (OUT/f"trials/seed_{seed}.json").exists():
                generate(session, renderer, opt, seed)
    finally:
        del renderer
        session.env.close()


if __name__ == "__main__":
    main()
