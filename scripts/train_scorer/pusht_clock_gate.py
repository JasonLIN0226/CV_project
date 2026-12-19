"""Training-only reader calibration and an audit of when the paired physical futures diverge."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F


@torch.inference_mode()
def calibrate(args):
    directory,data,d,reader,bases,archive=F.get_data(args)
    device=d['q'].device
    selector=F.R.Scorer().to(device).eval()
    weight=torch.load(archive/'scorers'/f'seed_{args.seed}.pt',map_location=device,weights_only=False)
    selector.load_state_dict(weight.get('scorer',weight))
    q=d['q'].cpu().numpy()
    last=int(max(q))
    n=len(q)
    dim=int(data['dim'])
    recent=np.zeros((n,last+1,2),np.float32)
    retained=np.zeros_like(recent)
    for ids in torch.arange(n,device=device).split(128):
        choices=F.trace(d,ids,selector)[1]
        for t in range(F.FIRST,int(d['q'][ids].max())+1):
            ii=torch.where(d['q'][ids]>=t)[0]
            rows=ids[ii];tt=torch.full_like(rows,t)
            pr,slots,fu=F.reader_input(d,rows,tt,choices[ii,t-F.FIRST])
            for value,store in ((0.,recent),(1.,retained)):
                mask=torch.full((len(rows),2),value,device=device)
                loss=F.mse(d,rows,tt,reader(pr,slots,mask,fu),dim)
                store[rows.cpu().numpy(),t]=loss.cpu().numpy()
    enabled=np.zeros((last+1,2),bool)
    by_clock=[]
    for t in range(F.FIRST,last):
        fit=(data['split']=='train')&(q>t)
        if not np.any(fit): continue
        e0=recent[fit,t].mean(0,dtype=np.float64)
        e1=retained[fit,t].mean(0,dtype=np.float64)
        enabled[t]=e1<e0
        by_clock.append(dict(clock=t,fit_rows=int(fit.sum()),recent=e0.tolist(),selected=e1.tolist(),use=enabled[t].tolist()))
    packed={'enabled':torch.tensor(enabled),'recent':torch.tensor(recent)}
    F.atomic_save(packed,directory/'clock-gate.pt')

    val=np.flatnonzero(data['split']=='validation')
    zs=[(np.load(archive/'features'/(data['id'][r]+'.npy')).astype(np.float32)-bases['mean'])/bases['std'] for r in val]
    groups=[np.flatnonzero(data['family'][val]==fam) for fam in np.unique(data['family'][val])]
    samples={}
    for t in range(F.FIRST,last+1):
        vv=np.flatnonzero(q[val]>=t)
        if not len(vv): continue
        ids=torch.tensor(val[vv],device=device)
        tt=torch.full_like(ids,t)
        frame_rows=[];masks=[]
        for r in val[vv]:
            mk=np.flatnonzero(data['marker'][r,:t-F.P.R+1])
            mk=mk[[0,-1]] if len(mk)>=2 else mk
            frame_rows.append(np.pad(mk,(0,2-len(mk))))
            masks.append([1.]*len(mk)+[0.]*(2-len(mk)))
        pr,slots,fu=F.reader_input(d,ids,tt,torch.tensor(np.stack(frame_rows),device=device))
        coeff=reader(pr,slots,torch.tensor(masks,device=device),fu)
        oracle=np.zeros((len(val),2))
        oracle[vv]=F.mse(d,ids,tt,coeff,dim).cpu().numpy()
        for g in groups:
            if np.any(q[val[g]]<t): continue
            refs=[zs[i] for i in g]
            present_same=all(np.array_equal(arr[t-F.P.R+1:t+1],refs[0][t-F.P.R+1:t+1]) for arr in refs[1:])
            ar=data['actions'][val[g],t-F.P.R:t+max(F.P.HORIZONS)]
            present_same=present_same and np.all(ar==ar[:1])
            for half,h in enumerate(F.P.HORIZONS):
                target=[arr[t+h] for arr in refs]
                diff=any(not np.array_equal(o,target[0]) for o in target[1:])
                kind='final' if t==q[val[g[0]]] else 'earlier'
                key=(kind,h,'distinct' if diff else 'same','same' if present_same else 'distinct')
                samples.setdefault(key,[]).extend(zip(recent[val[g],t,half].tolist(),oracle[g,half].tolist()))
    strata=[]
    for (kind,h,future,context),vals in sorted(samples.items()):
        x=np.asarray(vals)
        strata.append(dict(origin=kind,horizon=h,futures=future,recent_and_actions=context,n=len(x),
                           recent_mse=float(x[:,0].mean()),oracle_mse=float(x[:,1].mean())))
    out=args.out/args.version/f'seed_{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    (out/'clock_gate.json').write_text(json.dumps(dict(clocks=by_clock,strata=strata),indent=2))
    print('calibrated nonterminal horizon/clock cells',int(enabled.sum()),'of',len(by_clock)*2,flush=True)
    return packed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('data-root','work','out'): parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--version',required=True)
    args=parser.parse_args()
    directory=args.work/args.version/f'seed_{args.seed}'
    (directory/'canonical').mkdir(exist_ok=True)
    with (directory/'canonical'/'gate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (directory/'canonical'/'gated.pt').is_file():
            gate=calibrate(args)
            args.arm='gated'
            F.train(args,directory/'canonical',(gate['enabled'],gate['recent']))
    if not (directory/'canonical'/'complete.json').exists():
        print('Calibration fit ready for paired evaluation',flush=True)
        return
    args.canonical=True
    args.with_own=all((directory/(k+'.pt')).is_file() for k in ('own_terminal','own_dense'))
    F.evaluate(args)


if __name__=='__main__':
    main()
