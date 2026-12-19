"""Verify generated bank and report links; write immutable local qualification receipts."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'runs'
FETCH = RUNS/'physical_fetch_20261213'
PUSH = RUNS/'physical_fetchpush_20261214'
LIBERO = RUNS/'physical_libero_20261213'
INDEX = RUNS/'roadmap_20261212'
WORK = ROOT/'build/fetch_qualification'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def banks():
    files = {}
    for k in ('','patches_','load_','collision_','impulse_','length_'):
        for s in ('train','dev'):
            name = k+s
            meta = json.loads((FETCH/(name+'.json')).read_text())
            if k=='load_':
                expected = meta['hashes'][0]
            else:
                field = {'collision_':'bank','impulse_':'file','length_':'path'}.get(k,'sha256')
                expected = meta[field]
            path = WORK/(name+('.npy' if k=='impulse_' else '.npz'))
            assert digest(path)==expected, name
            files[str(path.relative_to(ROOT))] = expected
    for k,v in json.loads((FETCH/'transfer_banks.json').read_text())['banks'].items():
        path = WORK/f'transfer_{k}.npz'
        assert digest(path)==v
        files[str(path.relative_to(ROOT))] = v
    fresh = json.loads((FETCH/'replicate_banks.json').read_text())['banks']
    for k,v in zip(('collision','length'),fresh,strict=True):
        path = WORK/f'replicate_{k}.npz'
        assert digest(path)==v
        files[str(path.relative_to(ROOT))] = v
    for k in ('train','dev','insert_train','insert_dev'):
        path = ROOT/'build/fetchpush'/f'{k}.npz'
        v = json.loads((PUSH/f'{k}.json').read_text())['sha256']
        assert digest(path)==v
        files[str(path.relative_to(ROOT))] = v
    return files


def index():
    docs = [INDEX/'physical-qualification-20261214.md',INDEX/'physical-environment-evidence-20261213.md']
    files = docs+[Path(__file__)]
    for d in (FETCH, LIBERO, PUSH):
        files.extend(p for p in d.rglob('*') if p.is_file() and p.suffix in
                     {'.md','.py','.json','.png','.npz','.npy','.jpg','.toml','.yaml','.csv','.txt'})
    for d in ('scripts/evaluate','scripts/aggregate_results','tests/pusht'):
        for stem in ('fetch','libero'):
            files.extend((ROOT/d).glob(f'*physical_{stem}*.py'))
    links = 0
    for p in files:
        if p.suffix=='.json':
            json.loads(p.read_text(),parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
        if p.suffix!='.md':
            continue
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if target.startswith(('http:','https:','#')):
                continue
            assert (p.parent/target.split('#')[0]).exists(), (p,target)
            links += 1
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(files))}
    physical = banks()
    print(len(hashes),'evidence files,', links,'local links,',len(physical),'generated banks')
    lines = ''.join(f'{v}  {p}\n' for p,v in {**hashes,**physical}.items())
    path = INDEX/'physical-qualification-20261214.sha256'
    if path.exists():
        assert path.read_text()==lines
    else:
        with path.open('x') as f:
            f.write(lines)


if __name__=='__main__':
    index()
