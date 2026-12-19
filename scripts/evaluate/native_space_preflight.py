"""Verify public SPACE entry points and optionally compare public Assembly101 recording IDs.

Only a metadata HEAD goes to the gated feature file. No test annotations are read.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


SPACE = '5a073bcc303f006834bfb6ae0010c11747ded615'
TSM = '00d3c3bb3af75ce38ae406614a7cb034aecdebc0'
NAMES = '01835b08aebe563148bea21a7be7a7674bc432cb'
ASSET = 'TSM_features/C10095_rgb.zip'
DATA = 'cvml-nus/assembly101'


def public_rows(url):
    import requests
    digest = sha256()
    n = 0
    names = set()
    with requests.get(url,stream=True,timeout=(10,60)) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise RuntimeError(f'Incomplete public list, HTTP {r.status_code}')
        for line in r.iter_lines(chunk_size=65536):
            digest.update(line+b'\n')
            if not line.strip():
                continue
            n += 1
            name = line.split(maxsplit=1)[0]
            if b'/' not in name:
                names.add(name.decode())
            elif name.endswith(b'/C10095_rgb'):
                names.add(name.split(b'/')[0].decode())
    return names,dict(rows=n,normalized_sha256=digest.hexdigest())


def crosscheck(prep):
    raw = 'https://raw.githubusercontent.com/assembly-101/'
    all_names,info = public_rows(raw+f'assembly101-download-scripts/{NAMES}/recording_names.txt')
    base = raw+f'assembly101-action-recognition/{TSM}/TSM-action-recognition/data/'
    def participant(x):
        return prep['parse_recording'](x)[0]
    def partition(x):
        return prep['split_for_participant'](participant(x))
    tables = {'all_recording_names':all_names}
    details = {'recording_names.txt':info}
    for split,files in [('train',[f'train_combined_{i}.txt' for i in [1,2,3]]),
                        ('validation',['validation_combined.txt'])]:
        tables[split] = set()
        for f in files:
            seen,receipt = public_rows(base+f)
            details[f] = receipt
            tables[split].update(seen)
    tables['uncovered'] = all_names-tables['train']-tables['validation']
    return dict(public_sources=dict(tsm_commit=TSM,recording_list_commit=NAMES,files=details),
                recordings_by_space_split={k:dict(Counter(map(partition,v))) for k,v in tables.items()},
                shared_train_val_participants=len(set(map(participant,tables['train']))&
                                                  set(map(participant,tables['validation']))),
                shared_train_val_recordings=len(tables['train']&tables['validation']),
                public_names_missing_from_catalog=len((tables['train']|tables['validation'])-all_names))


def access():
    from huggingface_hub import hf_hub_url,get_hf_file_metadata
    url = hf_hub_url(DATA,ASSET,repo_type='dataset')
    try:
        md = get_hf_file_metadata(url,timeout=12)
        return dict(access='metadata available',size=md.size)
    except Exception as exc:
        return dict(error=type(exc).__name__,status=getattr(getattr(exc,'response',None),'status_code',None))


def check(root,online):
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    assert git('rev-parse','HEAD')==SPACE
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Expected clean tracked upstream code')
    checks = {}
    env = dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1')
    for name in ('train_assembly101','prepare_assembly101_tsm','train_predictor',
                 'fit_assembly101_slow_basis','build_assembly101_utility_banks'):
        result = subprocess.run([sys.executable,'-B',f'scripts/{name}.py','--help'],
                                cwd=root,capture_output=True,text=True,env=env,timeout=45)
        checks[name] = dict(exit_status=result.returncode,
                            error=None if not result.returncode else result.stderr.splitlines()[-1])
    sys.path.insert(0,str(root/'src'))
    prep = runpy.run_path(str(root/'scripts/prepare_assembly101_tsm.py'))
    import space
    config = space.load_config(root/'configs/space_k16.yaml')
    assert Path(space.__file__).resolve().is_relative_to(root)
    p = prep['PARTICIPANTS']
    assert len(set.union(*p.values()))==sum(map(len,p.values()))==48
    out = dict(space=SPACE,python=sys.version.split()[0],torch=prep['torch'].__version__,
               lmdb=prep['lmdb'].__version__,numpy=prep['np'].__version__,camera=prep['CAMERA_ID'],
               participants={k:len(v) for k,v in p.items()},capacity=config.capacity,
               horizons=config.horizons,context=config.predictor.local_context_len,
               missing_dataset_module=not (root/'src/memory_jepa/data/latent_dataset.py').is_file(),
               source_model_files=[f for f in git('ls-files').splitlines() if f.endswith(('.pt','.safetensors','.pth'))],
               extracted_manifest=(root/'data/latents/assembly101_tsm_v1_stride15/manifest.json').exists(),
               entry_points=checks)
    if online:
        out['feature_head'] = access()
        out['public_ids'] = crosscheck(prep)
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkout',type=Path)
    p.add_argument('--public-splits',action='store_true',help='Check feature metadata and stream public GitHub training/validation lists')
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    encoded = json.dumps(check(args.checkout.resolve(),args.public_splits),indent=2)
    if args.output:
        with args.output.open('x') as f:
            f.write(encoded+'\n')
    print(encoded)
