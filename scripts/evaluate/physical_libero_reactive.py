"""Render press observations for a memoryless, two-stage LIBERO controller."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as q

WORK = f.ROOT/"build/libero_physical"
AUDIT = f.OUT/"press"


def restore_family(session, seed):
    packet = q.load(seed, WORK/"f1")
    rgb = WORK/f"rgb_saved/seed_{seed}.npz"
    receipt = json.loads((f.OUT/f"rgb_saved/seed_{seed}.json").read_text())
    if receipt["array_sha256"] != f.sha(rgb):
        raise ValueError("Model state archive changed")
    with np.load(rgb, allow_pickle=False) as data:
        session.model.body_pos[:] = data["body_pos"]
        session.model.body_quat[:] = data["body_quat"]
    return packet


def generate(session, seed, renderer, options):
    packet = restore_family(session, seed)
    images, n = [], 0
    with np.load(WORK/f"f1/seed_{seed}.npz", allow_pickle=False) as data:
        for j, sibling in enumerate(packet["siblings"]):
            session.coefficients(sibling["mu"])
            state = data[f"state_{j}"], data[f"drive_{j}"]
            siblings = []
            for k in range(4):
                profile = [f.plan(k*4+i)[0] for i in range(4)]
                assert len(set(profile)) == 1
                point, steps, speed = profile[0]
                session.restore(state)
                clip = []
                for i in range(steps):
                    if session.step(f.control(session.obs["robot0_eef_pos"], point, speed)):
                        raise ValueError("Early success at press")
                    n += 1
                    if i >= steps-4:
                        renderer.update_scene(session.data, camera="agentview", scene_option=options)
                        clip.append(renderer.render().copy())
                siblings.append(clip)
            images.append(siblings)
    arr = np.asarray(images)
    if arr.shape != (3, 4, 4, 128, 128, 3) or arr.dtype != np.uint8:
        raise ValueError("Incorrect camera observations")
    path = WORK/f"press/seed_{seed}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, rgb=arr)
    rec = dict(family=seed, observations=f.sha(path), calls=n, code=f.sha(Path(__file__)),
               protocol=f.sha(f.OUT/"e3_protocol.md"), prior=f.sha(f.OUT/f"families/seed_{seed}.json"))
    with (AUDIT/f"seed_{seed}.json").open("x") as h:
        h.write(json.dumps(rec)+"\n")
    print(seed, n)


def main():
    AUDIT.mkdir(exist_ok=True)
    session = f.Session()
    session.start(13001)
    renderer = mj.Renderer(session.model, height=128, width=128)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[1] = 1
    try:
        for seed in (*f.FIT, *f.VAL):
            if not (AUDIT/f"seed_{seed}.json").exists():
                generate(session, seed, renderer, options)
    finally:
        del renderer
        session.env.close()


if __name__ == "__main__":
    main()
