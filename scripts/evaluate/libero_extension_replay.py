"""Check the controlled fixture against independently recomputed Panda motion."""
from pathlib import Path
import json
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import libero_extension_collect as src

OUT = src.OUT


def replay(session, seed, mass, inertia):
    with np.load(src.WORK / f'rgb_saved/seed_{seed}.npz',allow_pickle=False) as env:
        session.model.body_pos[:] = env['body_pos']
        session.model.body_quat[:] = env['body_quat']
    results = []
    with np.load(src.WORK / f'f1/seed_{seed}.npz',allow_pickle=False) as z:
        for scale,folder in ((1.,f.OUT),(src.SCALE,OUT)):
            session.model.body_mass[session.pid] = mass*scale
            session.model.body_inertia[session.pid] = inertia*scale
            session.mj.mj_setConst(session.model,session.data)
            rec = json.loads((folder/f'families/seed_{seed}.json').read_text())
            for j in src.IDX:
                r = rec['siblings'][j]
                session.coefficients(r['mu'])
                recent, _ = session.recent((z['anchor'],z['grip']))
                difference = np.abs(np.array(recent)-np.array(r['recent']))
                result = dict(seed=seed,scale=scale,mu=r['mu'],sensor_max=int(difference.max()))
                if seed in (13001,13013):
                    k = 4 if seed==13001 else 11
                    new = session.trial((z[f'state_{j}'],z[f'drive_{j}']),f.plan(k))
                    prior = r['choices'][k]
                    result.update(action=k,match=new==prior,success=new['success']==prior['success'],
                                  position_delta=np.linalg.norm(np.array(new['position'])-prior['position']))
                results.append(result)
    return results


def main():
    session = f.Session()
    begin = time.monotonic()
    try:
        session.start(13001)
        mass = session.model.body_mass[session.pid].copy()
        inertia = session.model.body_inertia[session.pid].copy()
        assert session.model.body_subtreemass[session.pid] == mass
        rows = []
        for seed in (*f.FIT,*f.VAL):
            rows.extend(replay(session,seed,mass,inertia))
        report = dict(results=rows, source=f.sha(Path(__file__)),all_recent_matched=sum(r['sensor_max']==0 for r in rows),
                      repeated=sum('match' in r for r in rows),exact=sum(r.get('match',False) for r in rows),
                      steps=session.count,time=time.monotonic()-begin)
        with (OUT/'replay.json').open('x') as dest:
            dest.write(json.dumps(report,allow_nan=False,indent=2)+'\n')
        print({k:v for k,v in report.items() if k!='results'})
    finally:
        session.env.close()


if __name__=='__main__':
    main()
