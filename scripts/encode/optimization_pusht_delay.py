"""Encode changed RGB only after checking compatibility with the archived representation."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from bounded_memory.environments.pusht.corpora import VERSIONS
from bounded_memory.environments.pusht.probe_pusht_cog_features import ENCODER
from bounded_memory.predictors.phase1.encoders import FrozenIJepa


def main():
    p=argparse.ArgumentParser()
    for key in ('data','work','report'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--version',required=True,choices=['v5b','v5c'])
    args=p.parse_args()
    corpus=VERSIONS[args.version]['corpus']
    base=args.data/corpus
    ref=args.data/(corpus+'-ijepa')/'features'
    replay=json.loads((args.report/'delay_replay.json').read_text())
    cfg={**ENCODER,'cache_dir':str(Path(os.environ['HF_HOME'])/'hub'),'batch_size':64}
    assert torch.cuda.is_available() and replay['variant']==args.version
    enc=FrozenIJepa(cfg,torch.device('cuda'))
    assert not enc.model.training and not any(p.requires_grad for p in enc.model.parameters())
    assert enc.metadata['resolved_revision']==cfg['revision']
    controls=[e for e in json.loads((base/'observation_index.json').read_text())['records']
              if e['split']=='train'][:4]
    maxerr=rel=0.
    for rec in controls:
        with np.load(base/rec['observations'],allow_pickle=False) as src:
            rgb=src['rgb'][:64]
        baseline=np.load(ref/(rec['id']+'.npy'))[:64]
        pred=enc.encode(rgb)
        maxerr=max(maxerr,float(np.abs(pred-baseline).max()))
        rel=max(rel,float(np.linalg.norm(pred-baseline)/np.linalg.norm(baseline)))
    print('compatibility',maxerr,rel,flush=True)
    if rel>1e-4 or maxerr>0.01:
        raise ValueError('Dispersion from archived I-JEPA features exceeds tolerance')
    report=dict(job=os.environ['SLURM_JOB_ID'],variant=args.version,torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),config=cfg,max_abs=maxerr,max_relative_l2=rel,
                compatibility_frames=4*64,splits={})
    for name in ('validation','train'):
        start=time.monotonic()
        with np.load(args.work/f'delay_replay_{name}.npz',allow_pickle=False) as packet:
            x=packet['rgb']
            index=packet['index']
            ids=packet['id']
            clocks=packet['clocks']
        frames=x.reshape(-1,96,96,3)
        assert len(frames)==replay['splits'][name]['frame_encodings']
        output=np.empty((len(frames),5120),np.float32)
        for i in range(0,len(frames),64):
            output[i:i+64]=enc.encode(frames[i:i+64])
            if i%4096==0:
                print(name,i,len(frames),time.monotonic()-start,flush=True)
        assert np.isfinite(output).all()
        dest=args.work/f'delay_features_{name}.npz'
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,z=output.reshape(*index.shape,5120),id=ids,index=index,clocks=clocks)
        tmp.replace(dest)
        report['splits'][name]=dict(encodings=len(output),seconds=time.monotonic()-start)
    (args.report/'delay_encoding.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
