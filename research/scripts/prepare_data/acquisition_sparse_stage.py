"""Stage verified development checksums and compact final weights in the synced mirror."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from bounded_memory.environments.pusht.corpora import VERSIONS

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'runs'
STUDY = 'acquisition_sparse_20261214'
VERS = ('v5b','v5c')


def put(file, data):
    file.parent.mkdir(exist_ok=True,parents=True)
    if file.exists():
        if file.read_bytes()!=data:
            raise ValueError(file)
        return
    tmp=file.with_suffix('.tmp.'+os.environ['SLURM_JOB_ID'])
    tmp.write_bytes(data)
    tmp.rename(file)


def native(root):
    results = {}
    for v in VERS:
        base = root/'pusht'/VERSIONS[v]['corpus']
        rows = json.loads((base/'observation_index.json').read_text())['records']
        dev = [x for x in rows if x['split']=='validation']
        assert [r['id'] for r in dev] == [f'cog_validation_{i:03d}_s{k}' for i in range(32) for k in range(3)]
        results[v] = []
        for row in dev:
            f = base/row['observations']
            assert f == base/'observations'/(row['id']+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==row['observations_sha256']
            item = {k:row[k] for k in ('id','environment_seed')}
            with np.load(f,allow_pickle=False) as arr:
                for k,dtype in [('actions_absolute',np.float32),('rgb',np.uint8)]:
                    x=np.ascontiguousarray(arr[k],dtype=dtype)
                    item[k]=hashlib.sha256(x.tobytes()).hexdigest()
            results[v].append(item)
    put(RUNS/STUDY/'native_hashes.json',(json.dumps(results,indent=2)+'\n').encode())


def export(root, sparse):
    models = [
        ('acquisition_crossover_20261212','crossover','',('mixed_B0','mixed_mixed_DP','mixed_mixed_CE','cold_DP')),
        ('acquisition_sampled_20261213','sampled','sampled',('cold_mixed_sampled',)),
        ('acquisition_mixed_start_20261213','sampled','sampled',('mixed_mixed_sampled',))
    ]
    if sparse:
        models = [(STUDY,arm,arm,(arm,)) for arm in ('mixed16','cold16','mixed4')]
    for folder,stem,sub,arms in models:
        for v in VERS:
            for seed in (17,29,43):
                dest = ROOT/'build'/STUDY/'weights'/v/str(seed)
                source = root/'reproduction'/folder/v/f'reader_{seed}'/sub
                info = json.loads((RUNS/folder/v/f'{stem}_{seed}.json').read_text())['fit']
                for arm in arms:
                    expected = info['checkpoint'] if sparse else info['arms'][arm]['sha256']
                    data = (source/('final.pt' if sparse else arm+'.pt')).read_bytes()
                    assert hashlib.sha256(data).hexdigest()==expected
                    put(dest/(arm+'.pt'),data)
        print('verified',folder,arms,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('native','sparse'))
    args=p.parse_args()
    work=Path(os.environ['BM_SCRATCH'])
    if args.phase=='native':
        native(work)
    export(work,args.phase=='sparse')
