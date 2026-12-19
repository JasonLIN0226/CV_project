"""Re-render a recorded decision in the consequential sliding regime."""
import json

import mujoco as mj
from PIL import Image

from scripts.evaluate import libero_next_slide as loader
from scripts.evaluate import libero_next_collect as src


def capture(run):
    seed = 15113
    parent, rec, state = loader.load(run,seed)
    low = json.loads((src.OUT/'slide'/parent.name).read_text())
    assert low['parent'] == src.f.sha(parent)
    renderer = mj.Renderer(run.model,height=480,width=480)
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[1] = 1
    cam = mj.MjvCamera()
    cam.lookat[:] = [.075,.165,.955]
    cam.distance = .53
    cam.azimuth = 176.
    cam.elevation = -30.
    dst = src.WORK/'side'
    dst.mkdir(exist_ok=True)
    for episode, action in [(rec['episodes'][0],13),(low['episodes'][0],13),(low['episodes'][0],1)]:
        branch = episode['trials'][action]
        run.change(*episode['pair'])
        run.restore(state)
        h, cap, n = src.ACTIONS[action]
        y = .35
        key = int(episode['pair'][0]*100)
        for t in range(n+10):
            if t in (0, 8, n, n+9):
                renderer.update_scene(run.data,camera=cam,scene_option=opt)
                Image.fromarray(renderer.render().copy()).save(dst/f'plate{key}_push{action}_frame{t}.png')
            if t==n+9:
                break
            if t==n:
                y, h, cap = run.obs['robot0_eef_pos'][1]-.01,1.02,.8
            run.command(y,h,cap)
            assert run.read()==branch['trace'][t]
        assert run.data.xpos[run.objects].tolist()==branch['position']
    del renderer


if __name__=='__main__':
    tray=src.Tray()
    try:
        capture(tray)
    finally:
        tray.env.close()
