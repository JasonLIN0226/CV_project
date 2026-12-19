"""Validate and materialize B's immutable inputs for a uniform H200 grid."""
import json
import os
from pathlib import Path
import shutil

import torch

from scripts.train_scorer.optimization_pusht_warm import digest, parse, write_json


def copy_once(source, target):
    if not target.exists():
        temp = target.with_suffix(f'.{os.getpid()}.tmp')
        shutil.copyfile(source, temp)
        temp.replace(target)
    if digest(target) != digest(source):
        raise ValueError(f'Copy failed verification {target}')


def load(path):
    return json.loads(path.read_text())


def prepare(args):
    if args.artifacts.name != 'optimization_h200_20261212' or args.out.name != args.artifacts.name:
        raise ValueError('Expected the H200 replication directory')
    key = Path(args.version) / f'reader_{args.seed}' / f'actor_{args.actor}'
    before, cross = 'optimization_pusht_20261212', 'optimization_crossover_20261212'
    root, out = args.artifacts / key, args.out / key
    old_root, old_out = args.artifacts.parent / before / key, args.out.parent / before / key
    for folder in (root, out):
        folder.mkdir(parents=True, exist_ok=True)
    source = old_root.parent / 'delay'
    dest = root.parent / 'delay'
    try:
        dest.symlink_to(source, target_is_directory=True)
    except FileExistsError:
        if dest.resolve(strict=True) != source.resolve(strict=True):
            raise
    actors = []
    for obj in ('terminal', 'dense'):
        base = f'warm_{obj}'
        meta = load(old_out / (base+'.json'))
        if not (meta['complete'] and meta['objective'] == obj and meta['train'] == 2880
                and meta['validation'] == 96 and meta['reader'] == args.seed
                and meta['actor'] == args.actor and meta['variant'] == args.version
                and meta['sha256'] == digest(old_root / (base+'.pt'))):
            raise ValueError(f'Unexpected supervisor for {key} {obj}')
        for delay in (5, 10, 20, 30, 'long'):
            old = load(old_out.parent / f'delay_{delay}.json')
            if not (old['reader_sha256'] == meta['reader_sha256'] and old['delay'] == delay
                    and (dest / f'{delay}.pt').stat().st_size > 0):
                raise ValueError('Delay table mismatch')
        copy_once(old_root / (base+'.pt'), root / (base+'.pt'))
        copy_once(old_out / (base+'.json'), out / (base+'.json'))
        if args.actor == args.seed:
            name = f'objective_{obj}_current_risk.json'
            copy_once(old_out / name, out / name)
        name = 'B3_' + obj
        src = args.artifacts.parent / cross / key / ('from_'+obj)
        receipt = args.out.parent / cross / key / ('from_'+obj)
        rec = load(receipt / (name+'.json'))
        cpu = load(receipt / (name+'_cpu.json'))
        if (args.version, args.seed, args.actor, obj) == ('v5c', 29, 17, 'terminal'):
            actors.append(dict(objective=obj, source='fit original B0 separately', warm=meta['sha256']))
            continue
        if not (rec['complete'] and rec['gpu'] == 'NVIDIA H200' and rec['updates'] == 1350
                and rec['metadata']['teacher'] == cpu['teacher'] == meta['sha256']
                and rec['reader_sha256'] == meta['reader_sha256'] and rec['start'] == obj
                and rec['metadata']['objective'] == obj and rec['metadata']['arm'] == 'B3'
                and cpu['source_sha256'] == digest(receipt / (name+'.json'))
                and cpu['sha256'] == digest(src / name / 'epoch_30.pt')):
            raise ValueError('Invalid B2b receipt')
        initial = torch.load(src / name / 'epoch_00.pt', weights_only=True, map_location='cpu')
        warm = torch.load(root / (base+'.pt'), weights_only=True, map_location='cpu')
        if initial.keys() != warm.keys() or any(not torch.equal(initial[k], warm[k]) for k in warm):
            raise ValueError('B0 weights differ from epoch zero')
        (root / name).mkdir(exist_ok=True)
        for epoch in range(31):
            checkpoint = f'epoch_{epoch:02d}.pt'
            copy_once(src / name / checkpoint, root / name / checkpoint)
        copy_once(receipt / (name+'.json'), out / (name+'.json'))
        actors.append(dict(objective=obj, source='B2b', warm=meta['sha256'], job=rec['job']))
    write_json(out / 'inputs.json', dict(job=os.environ.get('SLURM_JOB_ID'), key=str(key),
                                         starts=actors, complete=True))
    print('Verified', key, actors)


if __name__ == '__main__':
    prepare(parse().parse_args())
