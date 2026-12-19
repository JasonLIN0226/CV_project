"""Check which drawer is occupied before testing a retention policy."""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PIN = '830a31ae7c08fb99f514843275cd264a2bf36f16'
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'build' / 'rma_local'
OUT = ROOT / 'runs' / 'arena_physics_20261219'
DRAWERS = ('top', 'middle', 'bottom')


def configure(benchmark):
    root = benchmark / 'libero_fork' / 'libero'
    cfg = WORK / 'config'
    cfg.mkdir(parents=True, exist_ok=True)
    paths = dict(benchmark_root=root, assets=root/'assets', init_states=root/'init_files',
                 datasets=WORK, bddl_files=benchmark/'bddl')
    if not all(p.is_dir() for p in paths.values()):
        raise FileNotFoundError(str(paths))
    (cfg / 'config.yaml').write_text(json.dumps({k: str(v) for k, v in paths.items()}))
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg), NUMBA_CACHE_DIR=str(WORK/'numba'),
                      MPLCONFIGDIR=str(WORK/'mpl'), XDG_CACHE_HOME=str(WORK/'cache'))
    sys.path[:0] = [str(benchmark/'scripts'), str(root.parent)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(task, seeds, benchmark):
    import eval_common as ec
    import task2_26_reference_stage as checker
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = ec._resolve_bddl_path(task)
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False,
                     has_offscreen_renderer=False, has_renderer=False, ignore_done=True,
                     reward_shaping=True, control_freq=20, initialization_noise=None)
    rows = []
    try:
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            env.seed(seed)
            # The release wrapper loops on exceptions. Surface any failed reset.
            env.env.reset()
            for _ in range(10):
                env.step(ec.LIBERO_DUMMY_ACTION)
            sites = [f'wooden_cabinet_1_{s}_region' for s in DRAWERS]
            centers = np.stack([checker._current_site_pos(env, s) for s in sites])
            cheese = ec._body_pos(env, 'cream_cheese_1')
            butter = ec._body_pos(env, 'butter_1')
            dz = np.abs(centers[:, 2] - cheese[2])
            inside = [s for s, site in zip(DRAWERS, sites)
                      if env.env._eval_predicate(['in', 'cream_cheese_1', site])]
            m = env.sim.model
            supports = set()
            for c in env.sim.data.contact[:env.sim.data.ncon]:
                pair = [m.body_id2name(m.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
                if any('cream_cheese' in obj for obj in pair):
                    supports.update(obj for obj in pair if 'cream_cheese' not in obj)
            drawer = DRAWERS[int(dz.argmin())]
            rows.append(dict(seed=seed, cheese=cheese.tolist(), butter=butter.tolist(),
                             contacts=sorted(supports),
                             drawer_height_error=dz.tolist(), nearest=drawer, inside=inside,
                             correct=(drawer == 'top' if task == 4 else drawer != 'middle')))
    finally:
        env.close()
    return dict(task=task, input=sha(bddl), stage_names=[s.name for s in checker._task_specs(task)],
                resets=len(rows), nearest=dict(Counter(r['nearest'] for r in rows)),
                contained=dict(Counter(','.join(r['inside']) for r in rows)),
                contacts=dict(Counter(','.join(r['contacts']) for r in rows)),
                unique_butter=len({tuple(r['butter']) for r in rows}),
                unique_cheese=len({tuple(r['cheese']) for r in rows}),
                correct=sum(r['correct'] for r in rows), rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=Path, default=WORK/f'RoboMemArena-{PIN}'/'evaluation_benchmark')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    configure(benchmark)
    import mujoco
    import robosuite
    seeds = [40001] if args.smoke else range(41000, 41032)
    results = dict(commit=PIN, protocol=sha(OUT/'protocol.md'),
                   stage_check=sha(benchmark / 'scripts/task2_26_reference_stage.py'),
                   code=sha(Path(__file__)), mujoco=mujoco.__version__,
                   robosuite=robosuite.__version__, tasks=[])
    for task in [4, 5]:
        r = inspect(task, seeds, benchmark)
        print({k: v for k, v in r.items() if k not in ('rows','stage_names')}, flush=True)
        results['tasks'].append(r)
    if not args.smoke:
        with (OUT/'drawer_reset.json').open('x') as handle:
            json.dump(results, handle, indent=2)


if __name__ == '__main__':
    main()
