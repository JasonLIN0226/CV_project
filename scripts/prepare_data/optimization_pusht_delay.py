"""Replay the probe and store only RGB edits. No training or confirmation examples here."""
import argparse
import dataclasses
import hashlib
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src/bounded_memory/environments/pusht'))
import pusht_cog_marker_v5c as simulator
from corpora import VERSIONS
from prepare_pusht_cog_v4_data import sibling_classes

DELAYS = (5, 10, 20, 30)


def replay(task):
    root, rec, variant = task
    simulator.MARKER_RADIUS_PX = 4
    simulator.DISTRACTOR_DOTS = 2 if variant == 'v5c' else 0
    seed = rec['environment_seed']
    spec = simulator.sample_family(seed)
    cls = sibling_classes(seed)[int(rec['id'].split('_s')[-1])]
    src = root / rec['observations']
    assert rec['split'] in ('train','validation')
    assert hashlib.sha256(src.read_bytes()).hexdigest() == rec['observations_sha256']
    with np.load(src,allow_pickle=False) as f:
        rgb = f['rgb']
        actions = f['actions_absolute']
    q = rec['query_frame']
    unmarked, controls, phase = simulator.run_episode(dataclasses.replace(spec,marker_start=-10),cls)
    np.testing.assert_array_equal(controls.astype(np.float32),actions)
    assert phase.index('test') == q+1 and not np.any(unmarked['contacts'][:q+1])
    assert np.max(np.abs(unmarked['pose'][:q+1]-unmarked['pose'][0])) < 1e-7
    original = np.arange(spec.marker_start,spec.marker_start+3)
    check, _, _ = simulator.run_episode(spec,cls)
    pixel = check['marker_px'][original[0]]
    restored = unmarked['rgb'].copy()
    for j in original:
        restored[j] = simulator.draw_marker(restored[j],pixel)
    if not np.array_equal(restored,rgb) or not np.array_equal(check['rgb'],rgb):
        raise ValueError(f"Replay mismatch {rec['id']}, {np.count_nonzero(restored!=rgb)} pixels")
    native = q-4-original[-1]
    assert native > max(DELAYS)
    indices, images = [original], [unmarked['rgb'][original]]
    delays = DELAYS if rec['split']=='train' else (q-6,)
    for delay in delays:
        idx = np.arange(q-4-delay-2,q-4-delay+1)
        assert idx[0]>=0 and idx[-1]+4+delay==q
        changed = unmarked['rgb'].copy()
        for j in idx:
            changed[j] = simulator.draw_marker(changed[j],pixel)
        assert np.array_equal(changed[q-3:],rgb[q-3:])
        assert np.array_equal(np.where((changed!=unmarked['rgb']).any((1,2,3)))[0],idx)
        indices.append(idx)
        images.append(changed[idx])
    return np.stack(indices), np.stack(images), native, q


def main():
    p = argparse.ArgumentParser()
    for key in ('data','work','report'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--version',required=True,choices=['v5b','v5c'])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--pilot',action='store_true')
    args = p.parse_args()
    root = args.data/VERSIONS[args.version]['corpus']
    items = json.loads((root/'observation_index.json').read_text())['records']
    splits = {s:[r for r in items if r['split']==s] for s in ('train','validation')}
    families = {s:{r['family_id'] for r in items} for s,items in splits.items()}
    assert (len(families['train']),len(families['validation'])) == (960,32)
    assert not families['train'].intersection(families['validation'])
    label = 'delay_replay' + ('_pilot' if args.pilot else '')
    args.report.mkdir(parents=True,exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    result = dict(job=os.environ['SLURM_JOB_ID'],variant=args.version,delays=DELAYS,splits={})
    started = time.monotonic()
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        for name, records in splits.items():
            if args.pilot:
                records = records[:6]
            n = len(records)
            groups = 5 if name=='train' else 2
            dest = args.work/f'{label}_{name}.npz'
            images = np.empty((n,groups,3,96,96,3),np.uint8)
            indices = np.empty((n,groups,3),np.int32)
            clocks = np.empty((n,2),np.int32)
            tasks = ((root,r,args.version) for r in records)
            for i,(idx,rgb,native,q) in enumerate(pool.imap(replay,tasks,chunksize=3)):
                images[i],indices[i],clocks[i] = rgb,idx,[native,q]
                if (i+1)%300==0:
                    print(name,i+1,time.monotonic()-started,flush=True)
            ids = [r['id'] for r in records]
            assert n%3==0
            for start in range(0,n,3):
                assert len({r['family_id'] for r in records[start:start+3]})==1
                assert np.all(indices[start:start+3]==indices[start])
                for a,b in [(0,1),(0,2),(1,2)]:
                    assert np.array_equal(images[start+a,0],images[start+b,0])
                    assert (images[start+a,1:]!=images[start+b,1:]).any(axis=(2,3,4)).all()
            tmp = dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,rgb=images,index=indices,id=ids,clocks=clocks)
            tmp.replace(dest)
            result['splits'][name] = dict(episodes=n,families=n//3,
                native_delay=[int(clocks[:,0].min()),int(clocks[:,0].max())],
                earlier_display_delay=None if name=='train' else [int(clocks[:,1].min()-6),int(clocks[:,1].max()-6)],
                matched_actions=n,matched_original_rgb=n,matched_suffixes=n*(groups-1),
                frame_encodings=n*groups*3,simulator_rollouts=n*2,
                simulator_steps=2*sum(r['frames']-1 for r in records),seconds=time.monotonic()-started)
            print(name,result['splits'][name],flush=True)
    (args.report/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
