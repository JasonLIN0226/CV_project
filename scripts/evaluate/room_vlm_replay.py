"""Export development RGB only and replay one action per blind online overflow."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_feedback as H, room_exact_dp as D


def export(work, out):
    items = {}
    for task in ('open', 'switch'):
        worlds = H.rooms(work, task)
        data = H.make_examples(worlds, 'val')
        assert np.array_equal(np.unique(data['room']), np.arange(21,26))
        assert np.array_equal(data['goal'], np.tile(np.arange(3), 240))
        seq = []
        for n in range(0, 720, 3):
            w = worlds[data['room'][n]]
            frames = w['rgb'][data['mask'][n], data['view'][n,:10]]
            seq.append(np.concatenate([frames, w['transit'][data['route'][n] % 2]]))
        items[task+'_rgb'] = np.stack(seq)
        items[task+'_view'] = data['view'][::3]
        assert items[task+'_rgb'].shape == (240,15,40,40,3)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'observations.npz'
    np.savez_compressed(path, **items)
    (out/'export.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), keys=list(items)),indent=2)+'\n')


def summarize(work, out):
    previous = out.parents[1]/'room_feedback_20261211'
    source_digest=hashlib.sha256((out/'observations.npz').read_bytes()).hexdigest()
    assert source_digest==json.loads((out/'export.json').read_text())['sha256']
    transitions = D.transitions(previous/'deployment.json')
    intervals = np.array(list(itertools.product(range(5), repeat=5)))
    stats = {}
    for task in ('open', 'switch'):
        w = H.rooms(work, task)
        db = H.make_examples(w,'val')
        np.testing.assert_array_equal(db['room'],np.repeat(np.arange(21,26),144))
        np.testing.assert_array_equal(db['goal'],np.tile(np.arange(3),240))
        for off in (1,2):
            for key in ('view','color','mask','route'):
                np.testing.assert_array_equal(db[key][::3],db[key][off::3])
        source = out/f'{task}-actions.json'
        log = json.loads(source.read_text())
        assert log['export'] == json.loads((out/'export.json').read_text())['sha256']
        assert log['task'] == task and log['clocks'] == list(range(6,15))
        actions = np.array(log['actions'])
        assert actions.shape == (9,720) and np.isin(actions,range(3)).all()
        for i in (1,2):
            np.testing.assert_array_equal(actions[:-1,::3], actions[:-1,i::3])
        mem = np.tile([0,1],(720,1))
        for t, drops in enumerate(actions, 2):
            candidates = np.column_stack([mem,np.full(720,t)])
            mem = candidates[np.arange(3)[None,:]!=drops[:,None]].reshape(-1,2)
        blind = json.loads((out/f'{task}-blind.json').read_text())
        assert blind['export']==source_digest and blind['task']==task and blind['clocks']==log['clocks']
        assert not blind['goal_at_final_write'] and blind['reused']==hashlib.sha256(source.read_bytes()).hexdigest()
        np.testing.assert_array_equal(blind['actions'][:-1],actions[:-1])
        drops = np.array(blind['actions'][-1])
        assert np.isin(drops,range(3)).all()
        for i in (1,2):
            np.testing.assert_array_equal(drops[::3],drops[i::3])
        blind_mem = candidates[np.arange(3)[None,:]!=drops[:,None]].reshape(-1,2)
        methods = {}
        for seed in H.SEEDS:
            model = H.SiteReader()
            ckpt = torch.load(work/'fits'/task/f'seed_{seed}'/'models.pt', weights_only=True, map_location='cpu')
            model.load_state_dict(ckpt['reader'])
            with torch.inference_mode():
                for world in w.values():
                    world['read'] = model.eval()(H.images(world['rgb'])).sigmoid().reshape(8,6).numpy()
            v = H.sensors(w,db)
            f = H.frame_features(db,v)
            warm = D.selector(49,seed,ckpt['selectors']['terminal']).eval()
            for k, slots in [('vlm',blind_mem),('revealed',mem),('coverage',H.roll(f,None,'coverage')[1][-1]),
                             ('learned',H.roll(f,None,'learned',warm)[1][-1]),('fifo',np.tile([9,10],(720,1)))]:
                p = H.forecasts(db,v,14,slots)[:,1]
                predicted = (p>=.5).astype(int)
                after = np.array([transitions[(task,rm,start,g,c)] for rm,start,g,c in zip(
                    db['room'],db['route']%2,db['goal'],predicted)])
                goal = db['state'][np.arange(720),db['goal']]
                success = (after==goal)
                if k == 'learned':
                    base = json.loads((previous/f'{task}-{seed}.json').read_text())
                    ref = sorted((r for r in base['rows'] if r['method']=='terminal'), key=lambda r:r['episode'])
                    np.testing.assert_allclose(p,[r['p'] for r in ref],atol=1e-4)
                    np.testing.assert_array_equal(success,[r['correct'] for r in ref])
                hit = (db['view'][np.arange(720)[:,None],slots]//2 == db['goal'][:,None]).any(1)
                methods.setdefault(k,[]).append(np.stack([success,(p-goal)**2,hit],-1))
        rooms = {k:np.array(v).reshape(3,5,144,3).mean(2) for k,v in methods.items()}
        stats[task] = {}
        for k,arr in rooms.items():
            delta = (rooms['vlm']-arr).mean(0)
            stats[task][k] = dict(mean=arr.mean((0,1)).tolist(), seed_room=arr.tolist(),
                difference=delta.mean(0).tolist(),ci=np.quantile(delta[intervals].mean(1),[.025,.975],axis=0).tolist())
        print(task, {k:rec['mean'] for k,rec in stats[task].items()})
    (out/'scores.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],order=['success','brier','hit'],
        seeds=H.SEEDS,rooms=list(range(21,26)),tasks=stats),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('export','report'))
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    (export if args.mode=='export' else summarize)(args.work,args.out)
