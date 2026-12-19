"""Pin the public LeWM weights and check their structural interface without inference."""
import hashlib
import json
import os
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download

repo = 'quentinll/lewm-pusht'
base = Path(os.environ['BM_SCRATCH'])/'reproduction'/'independent_lewm_20261212'
out = Path(os.environ['BM_REPO'])/'runs'/'independent_lewm_20261212'
base.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
receipt=out/'assets.json'
if receipt.exists():
    revision=json.loads(receipt.read_text())['revision']
else:
    revision=HfApi(token=False).model_info(repo).sha
if not revision or len(revision)!=40:
    raise ValueError('Missing pinned revision')
print('Revision',revision,flush=True)
files={}
for filename in ('config.json','weights.pt'):
    path=Path(hf_hub_download(repo,filename,revision=revision,token=False,cache_dir=base/'hf'))
    sha=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):
            sha.update(block)
    files[filename]=dict(sha256=sha.hexdigest(),size=path.stat().st_size)
    if filename=='config.json':
        cfg=json.loads(path.read_text())
        print('Configuration',cfg,flush=True)
    else:
        state=torch.load(path,weights_only=True,map_location='cpu')
if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):
    raise ValueError('Expected a plain tensor state dict')
record=dict(repository=repo,revision=revision,files=files,configuration=cfg,job=os.getenv('SLURM_JOB_ID'),
            tensors={k:list(v.shape) for k,v in state.items()},inference=False)
tmp=receipt.with_suffix('.tmp')
tmp.write_text(json.dumps(record,indent=2)+'\n')
tmp.replace(receipt)
print('Receipt',len(state),files)
