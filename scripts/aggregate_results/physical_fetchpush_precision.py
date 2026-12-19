"""Check how the value of knowing physics changes with placement accuracy."""
from pathlib import Path
import json

from scripts.aggregate_results import physical_fetchpush_pose as Q

OUT = Q.OUT
CASES = (('pose',50,5), ('pose',25,10), ('pose',25,5), ('translate',25,10), ('rotate',50,5))


def relabel(b,mm,angle):
    safe = ~b['violation'][...,None]
    rotate = (b['yaw_error']<=angle) & (b['tilt'][...,None]<=10.) & safe
    return dict(b,rotate=rotate, translate=(b['distances']<mm*.001) & safe,
                pose=rotate & (b['distance'][...,None]<mm*.001), radius=mm*.001)


def run():
    a0,b0 = Q.read('train'),Q.read('dev')
    previous = json.loads((OUT/'scores.json').read_text())
    for task in Q.TASKS:
        Q.np.testing.assert_array_equal(relabel(b0,50,10)[task],b0[task])
        assert previous['tasks'][task]['physics']['joint_gain']['mean'] < .15
    results = {}
    for task,d,r in CASES:
        a,b = [relabel(h,d,r) for h in (a0,b0)]
        key = f'{task}_{d}_{r}'
        scores = Q.K.E.L.factors(b[task])
        scores['recent'] = Q.K.paired(Q.scoring(b[task].reshape(-1,16,5),Q.recent(a,b,a[task].reshape(-1,16,5))))
        scores['gain_change'] = scores['joint_gain']-previous['tasks'][task]['physics']['joint_gain']['families']
        stats = Q.C.summarize(scores)
        Q.K.intervals(stats,scores)
        print(key, {k:round(stats[k]['mean']*100,2) for k in ('joint_gain','best_common','ceiling','recent')},flush=True)
        results[key] = dict(physics=stats,controls={})
    for task,d,r in CASES:
        k = f'{task}_{d}_{r}'
        row = results[k]
        if row['physics']['joint_gain']['mean'] < .15:
            continue
        a,b = [relabel(h,d,r) for h in (a0,b0)]
        for sensor in dict(pose=['yaw','coarse'],translate=['translate'],rotate=['yaw'])[task]:
            if sensor=='coarse':
                for bank in (a,b):
                    bank['distance'] = Q.np.where(bank['distance']<bank['radius'],0.,.10)
            rec = Q.evaluate(a,b,task,sensor,task=='pose')
            row['controls'][sensor] = rec
            print(k,sensor,rec['best'], {m:round(rec['scores'][m]['mean']*100,2) for m in
                 ('recent','full','project',rec['best'],'lead','privileged','upper_lead','exact_measurement')},flush=True)
    paths = [Path(__file__),Path(Q.__file__), OUT/'precision.md',OUT/'scores.json']
    return dict(tasks=results,hashes={str(p.relative_to(Q.L.ROOT)):Q.L.sha(p) for p in paths})


if __name__ == '__main__':
    result = run()
    with (OUT/'precision.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
