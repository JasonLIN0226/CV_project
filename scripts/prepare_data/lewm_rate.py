"""Read the pinned v5b archive, encode off-grid observations and preserve native records."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from bounded_memory.environments.pusht.corpora import VERSIONS
from scripts.prepare_data import independent_lewm_native as base


def split(stage):
    src = Path(os.environ['BM_SCRATCH'])/'pusht'/VERSIONS['v5b']['corpus']
    index = src/'observation_index.json'
    assert base.digest(index.read_bytes())=='d255c444142bdf61047e796262300a5006246ef32970c346659a557c2b20a354'
    key = 'reader' if stage=='train' else 'validation'
    return src,base.split(json.loads(index.read_text())['records'],stage)[key]


def raw(src, r):
    p = src/'observations'/(r['id']+'.npz')
    assert p==src/r['observations'] and base.digest(p.read_bytes())==r['observations_sha256']
    q = r['query_frame']
    with np.load(p,allow_pickle=False) as z:
        x = z['rgb'][:q+1]
    assert x.shape==(q+1,96,96,3) and x.dtype==np.uint8
    keep = np.arange(q+1)%5 != q%5
    return q, torch.from_numpy(x[keep]), (x[:q-10] if r['split']=='validation' else None)


@torch.inference_mode()
def encode(part):
    sys.addaudithook(base.guard)
    begin = time.perf_counter()
    assert 0<=part<=4
    stage = 'train' if part<4 else 'validation'
    name = 'reader' if part<4 else 'validation'
    old = Path(os.environ['BM_REPO'])/'runs/independent_lewm_20261212'
    out = old.parent/'lewm_rate_20261214'
    home = Path(os.environ['BM_SCRATCH'])/'reproduction/independent_lewm_20261212'
    folder = home.parent/out.name
    folder.mkdir(exist_ok=True)
    save, report = folder/f'part_{part}.pt', out/f'part_{part}.json'
    if save.exists() or report.exists():
        raise FileExistsError(save)
    src, records = split(stage)
    arch = json.loads((old/f'native_{stage}.json').read_text())[name]
    assert base.digest(' '.join(r['id'] for r in records).encode())==arch['episode_order_sha256']
    native = home/'native_v1'/f'{name}.pt'
    assert base.digest(native.read_bytes())==arch['pack_sha256']
    native = torch.load(native,map_location='cpu',weights_only=True)
    indices = list(range(len(records)))
    if part<4:
        indices = indices[part::4]
    model = base.load(home,old)
    enc_seconds = 0.
    forward_batches = 0
    frames,clocks,checks = [],[],[]
    for a in range(0,len(indices),24):
        idx = indices[a:a+24]
        rawdata = [raw(src,records[i]) for i in idx]
        if part==4:
            checks.extend([base.digest(v[2].tobytes()) for v in rawdata])
        stacked = torch.cat([v[1] for v in rawdata])
        s = time.perf_counter()
        calls = stacked.split(32)
        encoded = torch.cat([model.encode(x) for x in calls])
        enc_seconds += time.perf_counter()-s
        forward_batches += len(calls)
        for i,(q,x,_),new in zip(idx,rawdata,encoded.split([len(v[1]) for v in rawdata])):
            assert q//5==native['q'][i].item()
            old_mask = torch.arange(q+1)%5==q%5
            all_x = torch.empty(q+1,192)
            all_x[old_mask] = native['x'][i,:q//5+1]
            all_x[~old_mask] = new
            clocks.append(q)
            frames.append(all_x)
        if a%120==0:
            print('part',part,'completed',a+len(idx),'/',len(indices),flush=True)
    packed = dict(q=torch.tensor(clocks),x=pad_sequence(frames,batch_first=True))
    assert packed['x'].isfinite().all()
    q = packed['q']
    extra = int((q-q//5).sum())
    assert extra==sum(len(z)-1-(len(z)-1)//5 for z in frames)
    receipt = dict(part=part,stage=stage,source=base.digest(Path(__file__).read_bytes()),
                   native=arch['pack_sha256'],protocol=base.digest((out/'protocol.md').read_bytes()),
                   config=base.digest((out/'config.json').read_bytes()),
                   job=os.environ['SLURM_JOB_ID'],array=os.environ['SLURM_ARRAY_JOB_ID'],
                   n=len(indices),native_observations=int((q//5+1).sum()),
                   native_target_encodings=len(q),native_cached_forecasts=len(q)*2,
                   extra_encodings=extra,encoder_batches=forward_batches,encoder_seconds=enc_seconds,
                   cpu_count=torch.get_num_threads(),torch=str(torch.__version__))
    if part==4:
        exposure = [len(set(checks[i:i+3])) for i in range(0,len(checks),3)]
        receipt['early_rgb_distinct'] = exposure
        diff = (native['pred']-native['target']).square().mean(-1).numpy()
        with np.load(old/'v5b_outcomes.npz') as previous:
            np.testing.assert_allclose(diff,previous['observed'][:,:2],rtol=0,atol=1e-5)
        receipt['A0'] = diff.mean(0).tolist()
        receipt['maximum_clock'] = int(q.max())
        receipt['minimum_clock'] = int(q.min())
    torch.save(packed,save.with_suffix('.tmp'))
    save.with_suffix('.tmp').replace(save)
    receipt.update(pack=base.digest(save.read_bytes()),seconds=time.perf_counter()-begin)
    with report.open('x') as fd:
        fd.write(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(receipt)


if __name__=='__main__':
    encode(int(sys.argv[1]))
