"""Raw MuJoCo RGB illustrations of the fixture-0 matched friction interventions."""
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from PIL import Image

import physical_libero as f


def main():
    work = f.ROOT/"build/libero_physical/f1"
    src = work/"seed_0.npz"
    result = json.loads((f.OUT/"families/seed_0.json").read_text())
    if f.sha(src) != result["state_file_sha256"]:
        raise ValueError("Changed snapshot")
    session = f.Session()
    session.start(0)
    if session.meta["model"] != result["metadata"]["model"]:
        raise ValueError("Changed model")
    m, d = session.model, session.data
    print([m.camera(i).name for i in range(m.ncam)])
    dest = f.OUT/"fixture"
    dest.mkdir(exist_ok=True)
    renderer = mj.Renderer(m, height=448, width=448)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[1] = 1
    with np.load(src, allow_pickle=False) as z:
        for i, twin in enumerate(result["siblings"]):
            session.coefficients(twin["mu"])
            state = z[f"state_{i}"], z[f"drive_{i}"]
            session.restore(state)
            def save(t):
                renderer.update_scene(d, camera="agentview", scene_option=options)
                rgb = renderer.render()
                Image.fromarray(rgb).save(dest/f"friction_{i}_t{t:03d}.png")
            save(0)
            rec = session.trial(state, f.plan(0), render=save)
            if rec != twin["choices"][0]:
                raise ValueError("Replay differs")
            print(i, rec)
    del renderer
    session.env.close()


if __name__ == "__main__":
    main()
