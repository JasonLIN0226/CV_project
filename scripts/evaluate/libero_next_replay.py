"""Replay counterfactuals from disk, with an optional raw MuJoCo camera illustration."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import libero_next_collect as src
from scripts.evaluate import libero_next_slide as slide

OUT = src.OUT


def interrupted(run, seed=15111):
    _, rec, state = slide.load(run, seed)
    branch = rec['episodes'][2]['trials'][3]
    assert branch['unsafe'] and branch['loss']
    run.change(*src.MATERIALS[2])
    run.restore(state)
    h, c, _ = src.ACTIONS[3]
    start = run.data.time
    measurements = []
    for i in range(9):
        a = run.command(.35, h, c)
        assert branch['trace'][i] == run.read()
        assert branch['drive'][i] == a.tolist()
        p, b = run.data.xpos[run.objects]
        measurements.append([float(run.data.time), float(np.linalg.norm(p[:2] - b[:2]))])
    assert abs(measurements[-1][0] - start - .45) < 1e-8
    assert measurements[-1][1] > .045
    return dict(seed=seed, sibling=2, candidate=3, irreversible_gap=.045, start=float(start),
                gaps=measurements, material=src.MATERIALS[2])


def replay(run, all_rates):
    checked = []
    for i, seed in enumerate((15113,15118,15123,15128)):
        _, rec, state = slide.load(run, seed)
        assert run.meta['source'] == rec['meta']['source']
        for j, ep in enumerate(rec['episodes']):
            action_id = (4*i+j+1)%16
            run.change(*ep['pair'])
            assert run.transit(state,src.ACTIONS[action_id]) == ep['trials'][action_id]
            checked.append([seed,*ep['pair'],action_id])
        if all_rates:
            for j, ep in enumerate(json.loads((OUT / 'slide'/ f'seed_{seed}.json').read_text())['episodes']):
                action_id = (4*i+j+1)%16
                run.change(*ep['pair'])
                assert run.transit(state,src.ACTIONS[action_id]) == ep['trials'][action_id]
                checked.append([seed,*ep['pair'],action_id])
    return checked


def pictures(run):
    import mujoco as mj
    from PIL import Image
    _, rec, state = slide.load(run, 15113)
    renderer = mj.Renderer(run.model, height=480, width=480)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[1] = 1
    camera = mj.MjvCamera()
    camera.lookat[:] = [.075,.15,.915]
    camera.distance = .46
    camera.azimuth = 110.
    camera.elevation = -58.
    dest = src.WORK / 'camera'
    dest.mkdir(exist_ok=True)
    for j, action in ((0,13), (2,13), (2,2), (2,10)):
        run.change(*src.MATERIALS[j])
        run.restore(state)
        height, cap, steps = src.ACTIONS[action]
        y = .35
        branch = rec['episodes'][j]['trials'][action]
        for t in range(steps+10):
            if t in (0, 8, steps + 9):
                renderer.update_scene(run.data, camera=camera, scene_option=options)
                frame = renderer.render().copy()
                Image.fromarray(frame).save(dest/f'material{j}_action{action}_time{t}.png')
            if t == steps+9:
                break
            if t == steps:
                y, height, cap = run.obs['robot0_eef_pos'][1] - .01, 1.02, .8
            run.command(y, height, cap)
            assert run.read() == branch['trace'][t]
        assert run.data.xpos[run.objects].tolist() == branch['position']
    del renderer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pictures', action='store_true')
    args = parser.parse_args()
    run = src.Tray()
    try:
        if args.pictures:
            pictures(run)
            return
        initial = run.count
        report = dict(source=src.f.sha(Path(__file__)), checks=replay(run,True), stopped=interrupted(run))
        report.update(commands=run.count-initial)
        with (OUT/'replay.json').open('x') as file:
            file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(report)
    finally:
        run.env.close()


if __name__ == '__main__':
    main()
