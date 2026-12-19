"""Change only the reader that prices candidate deletions, then score with one calibrated reader."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_feedback as H


def score(db,values,paths):
    n=len(values);rows=np.arange(n);earlier=np.zeros(n)
    for t,mem in enumerate(paths,H.FIRST):
        p=H.forecasts(db,values,t,mem)
        predicted=np.where(db['command'][:,t],p,1-p)
        error=((predicted-db['outcome'][:,t])**2).mean(1)
        if t<H.T-1: earlier+=error
    view=db['view'][rows[:,None],mem]
    hit=((view>=0)&(view//2==db['goal'][:,None])).any(1)
    return p[:,0],error,earlier/(H.T-H.FIRST-1),hit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--index',required=True,type=int,choices=range(6));args=ap.parse_args()
    task=('open','switch')[args.index//3];seed=H.SEEDS[args.index%3]
    worlds=H.rooms(args.work,task)
    train=H.make_examples(worlds,'train');val=H.make_examples(worlds,'val')
    reader=H.fit_reader(worlds,seed)
    folder=args.work/'fits'/task/f'seed_{seed}'
    weights=torch.load(folder/'models.pt',map_location='cpu',weights_only=True)
    reader.load_state_dict(weights['reader']);reader.eval()
    with torch.inference_mode():
        for w in worlds.values():
            w['read']=reader(H.images(w['rgb'])).sigmoid().reshape(8,6).numpy()
    raw_train=H.sensors(worlds,train);raw_val=H.sensors(worlds,val)
    cal_train=H.sensors(worlds,train,'cal');cal_val=H.sensors(worlds,val,'cal')
    costs=H.tables(train,cal_train)
    features=H.frame_features(val,raw_val)
    paths={'coverage':H.roll(features,np.random.default_rng(seed+1),'coverage')[1]}
    updated={}
    for key in ('terminal','dense'):
        initial=H.Scorer(hidden=48)
        initial.phi[0]=torch.nn.Linear(features.shape[-1]*4+1,48)
        initial.load_state_dict(weights['selectors'][key]);initial.eval()
        paths[key+'_old']=H.roll(features,np.random.default_rng(seed+1),'learned',initial)[1]
        fitted=H.fit_selector(train,raw_train,costs,seed,key=='dense')
        paths[key+'_new']=H.roll(features,np.random.default_rng(seed+1),'learned',fitted)[1]
        updated[key]=fitted.state_dict()
    baseline=json.loads((args.out/f'{task}-{seed}.json').read_text())
    original=sorted((r for r in baseline['rows'] if r['method']=='dense_calibrated'),key=lambda r:r['episode'])
    receipts={};records={}
    for name,path in paths.items():
        p,final,early,hit=score(val,cal_val,path)
        if name=='dense_old':
            for k,value in [('p',p),('final',final),('early',early),('hit',hit)]:
                receipts[k]=float(np.max(np.abs(value.astype(float)-np.array([r[k] for r in original]))))
            if max(receipts.values())>1e-4:
                raise ValueError(f'Could not replay the matched readout-only control: {receipts}')
        records[name]={'p':p.tolist(),'final':final.tolist(),'early':early.tolist(),'hit':hit.tolist()}
    rows=np.arange(len(val['goal']))
    result={'task':task,'seed':seed,'job':os.environ.get('SLURM_JOB_ID'),'control_max_errors':receipts,
            'room':val['room'].tolist(),'site':val['goal'].tolist(),'reset':(val['route']%2).tolist(),
            'goals':val['state'][rows,val['goal']].tolist(),'methods':records}
    dest=folder/'calibrated_cost_selectors.pt';tmp=dest.with_suffix('.tmp');torch.save(updated,tmp);tmp.replace(dest)
    out=args.out/'calibrated_cost';out.mkdir(exist_ok=True)
    dest=out/f'{task}-{seed}.json';tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,separators=(',',':')));tmp.replace(dest)
    print(task,seed,'matched reader replay',receipts,flush=True)


if __name__=='__main__':
    main()
