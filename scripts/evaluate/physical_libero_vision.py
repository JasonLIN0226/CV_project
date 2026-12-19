"""Replay sparse agentview RGB clips with the original simulator and no action selection."""
import json
import time
import random

import mujoco as mj
import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as score


def capture(session, renderer, options, seed, cache):
    started = time.perf_counter()
    raw = score.load(seed, cache/"f1")
    session.coefficients(.95)
    np.random.seed(seed)
    random.seed(seed)
    session.env.seed(seed)
    session.env.env.reset()
    session.env.sim.forward()
    position = session.data.xpos[session.pid].tolist()
    if position != raw["initial_plate"]:
        raise ValueError(("Seed mismatch", seed, position, raw["initial_plate"]))
    def frame():
        renderer.update_scene(session.data, camera="agentview", scene_option=options)
        return renderer.render().copy()
    all_images = []
    with np.load(cache/f"f1/seed_{seed}.npz", allow_pickle=False) as packet:
        anchor = packet["anchor"], packet["grip"]
        for j, sibling in enumerate(raw["siblings"]):
            session.coefficients(sibling["mu"])
            session.restore(anchor)
            images = [frame()]
            for z, item in zip(f.PROBES, sibling["probes"]):
                actions = [((.072, .0, z), 16, .7), ((.09, .268, z), 24, .95)]
                probe = session.trial(anchor, actions, True, lambda t: images.append(frame()))
                if probe != item:
                    raise ValueError("Changed calibration")
            session.restore(anchor)
            for _ in range(4):
                session.step(np.r_[np.zeros(6), -1.])
                images.append(frame())
            state = session.capture()
            np.testing.assert_array_equal(state[0], packet[f"state_{j}"])
            np.testing.assert_array_equal(state[1], packet[f"drive_{j}"])
            all_images.append(images)
    session.coefficients(.95)
    x = np.array(all_images)
    if x.shape != (3, 11, 128, 128, 3) or x.dtype != np.uint8:
        raise ValueError("Unexpected camera")
    path = cache/f"rgb_saved/seed_{seed}.npz"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, rgb=x, body_pos=session.model.body_pos, body_quat=session.model.body_quat)
    delta = np.abs(x[:, -4:].astype(int)-x[:1, -4:].astype(int))
    meta = dict(seed=seed, validation_sha256=f.sha(f.OUT/"families"/f"seed_{seed}.json"),
                array_sha256=f.sha(path), script=f.sha(f.Path(__file__)),
                rgb_sha256=f.sha(x.tobytes()), protocol=f.sha(f.OUT/"vision_protocol.md"),
                elapsed=time.perf_counter()-started, diff_channels=int(np.count_nonzero(delta)),
                maximum_delta=int(delta.max()), matched_snapshots=3, matched_calibrations=9)
    output = f.OUT/"rgb_saved"/f"seed_{seed}.json"
    output.parent.mkdir(exist_ok=True)
    with output.open("x") as handle:
        handle.write(json.dumps(meta, allow_nan=False)+"\n")
    print(seed, round(meta["elapsed"], 2), meta["diff_channels"], meta["maximum_delta"])


def main():
    session = f.Session()
    renderer = mj.Renderer(session.model, height=128, width=128)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[1] = 1
    cache = f.ROOT/"build/libero_physical"
    try:
        for seed in (*f.FIT, *f.VAL):
            if (f.OUT/"rgb_saved"/f"seed_{seed}.json").exists():
                continue
            for _ in range(120):
                if (f.OUT/"families"/f"seed_{seed}.json").exists():
                    break
                time.sleep(2)
            capture(session, renderer, options, seed, cache)
    finally:
        del renderer
        session.env.close()


if __name__ == "__main__":
    main()
