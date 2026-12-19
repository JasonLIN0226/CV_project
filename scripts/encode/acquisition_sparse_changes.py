"""Sharded encoding of the v5c distractor intervention on Slurm CPU workers."""
import io
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts.encode.acquisition_sparse_hold import (ENCODER,FrozenIJepa,ROOT,RUNS,STUDY,VERSIONS,put,sha)


def encode():
    cache=ROOT/'build'/STUDY
    out=RUNS/STUDY
    home=Path(os.environ['BM_SCRATCH'])
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    n=int(os.environ.get('N_PARTS','12'))
    replay=json.loads((out/'changes_replay.json').read_text())['versions']['v5c']
    path=cache/'changes_new_v5c.npy'
    assert sha(path)==replay['new_rgb_sha256']
    frames=np.load(path,allow_pickle=False,mmap_mode='r')
    assert frames.shape==(replay['novel_count'],96,96,3)
    a,z=index*len(frames)//n,(index+1)*len(frames)//n
    basis=home/'reproduction/acquisition_pusht_20261212/v5c/bases.pt'
    digest=sha(basis)
    assert digest==json.loads((out/'v5c/cold4_17.json').read_text())['fit']['signature']['basis']
    b=torch.load(basis,map_location='cpu',weights_only=True)
    cfg={**ENCODER,'cache_dir':str(Path(os.environ['HF_HOME'])/'hub'),'batch_size':16}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=FrozenIJepa(cfg,device)
    assert model.metadata['resolved_revision']==cfg['revision']
    assert not model.model.training and not any(p.requires_grad for p in model.model.parameters())
    corpus=VERSIONS['v5c']['corpus']
    images,targets=[],[]
    for i in (0,54,81,93):
        eid=f'cog_validation_{i//3:03d}_s0'
        with np.load(home/'pusht'/corpus/'observations'/(eid+'.npz'),allow_pickle=False) as pack:
            images.extend(pack['rgb'][[42,44]])
        targets.extend(np.load(home/'pusht'/(corpus+'-ijepa')/'features'/(eid+'.npy'),allow_pickle=False)[[42,44]])
    control=model.encode(np.stack(images))
    absolute=float(np.abs(control-targets).max())
    relative=float(np.linalg.norm(control-targets)/np.linalg.norm(targets))
    print('native compatibility',index,absolute,relative,flush=True)
    assert absolute<.01 and relative<1e-4
    start=monotonic()
    features=[]
    for first in range(a,z,16):
        batch=model.encode(np.asarray(frames[first:min(z,first+16)]))
        x=torch.from_numpy(batch)
        features.append(((x-b['mean'])/b['std']-b['center']) @ b['proj'])
        if (first-a)%128==0:
            print('processed',first-a+len(x),'of',z-a,'seconds',round(monotonic()-start,2),flush=True)
    x=torch.cat(features)
    assert x.shape==(z-a,128) and torch.isfinite(x).all()
    dest=cache/f'changes_p_{index:02}.npy'
    buf=io.BytesIO()
    np.save(buf,x.numpy(),allow_pickle=False)
    put(dest,buf.getvalue())
    info=dict(index=index,parts=n,start=a,end=z,basis=digest,source=sha(path),feature=sha(dest),
              encoder=cfg['revision'],script=sha(Path(__file__)),device=str(device),
              relative=relative,absolute=absolute)
    put(out/f'changes_encode_{index:02}.json',(json.dumps(info,indent=2)+'\n').encode())


if __name__=='__main__':
    encode()
