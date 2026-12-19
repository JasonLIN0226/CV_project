"""Warm up the macOS renderer on the original seed before collecting even reset IDs."""
import random

import mujoco as mj
import numpy as np

from scripts.evaluate import physical_libero_e4_collect as d


def main():
    first = 13001
    rgb, _ = d.camera.read(first)
    session = d.f.Session()
    renderer = mj.Renderer(session.model, height=128, width=128)
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[1] = 1
    try:
        np.random.seed(first)
        random.seed(first)
        session.env.seed(first)
        session.env.env.reset()
        session.env.sim.forward()
        with np.load(d.restore.WORK/f"f1/seed_{first}.npz", allow_pickle=False) as z:
            session.restore((z["anchor"], z["grip"]))
        renderer.update_scene(session.data, camera="agentview", scene_option=opt)
        np.testing.assert_array_equal(renderer.render(), rgb[0,0])
        for seed in (*d.f.FIT, *d.f.VAL)[1::2]:
            if not (d.OUT/f"trials/seed_{seed}.json").exists():
                d.generate(session, renderer, opt, seed)
    finally:
        del renderer
        session.env.close()


if __name__ == "__main__":
    main()
