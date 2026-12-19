"""Validate the complete Mac replay of stage 26446449, then install absent B3 reports only."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import roadmap_b_local as replay
from scripts.prepare_data.roadmap_b_local import BASE, EXPORT, STUDY, identity
from scripts.train_scorer.optimization_pusht_warm import digest, write_json


JOB = '26446449'
STAGE_HASH = 'e3fb061bbff002d7b89dec5ff0ef61b4d500de24287bff5933d56ccf105809e8'
FOLDER = EXPORT / JOB
OUT = replay.OUT
CHECK = OUT / f'validated_{JOB}.json'
CROSS = Path('runs/optimization_crossover_20261212')


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inspect_case(spec, record, checksum):
    i, obj = spec['index'], spec['objective']
    variant, seed, actor, key = identity(i)
    name = f'B3_{obj}'
    rel = key / (name+'_nodes.json')
    src = (OUT if i else OUT/'parity') / rel
    target = BASE / rel
    require(digest(src) == checksum, src)
    result = read(src)
    proof = result['source']
    fit_path = BASE / key / (name+'.json')
    fit = read(fit_path)
    paired = read(CROSS / key / f'from_{obj}' / (name+'_cpu.json'))
    require((variant, seed, actor, obj, 'B3', JOB) ==
            (result['variant'], result['reader'], result['actor'], proof['objective'],
             proof['arm'], proof['stage_job']), src)
    require(result['device'] == 'cpu' and result['cpus'] == 3 and result['job'] is None, src)
    require(spec['receipt_sha256'] == digest(fit_path) == proof['fit_sha256'] == paired['source_sha256']
            and spec['fit_job'] == fit['job'] == proof['fit_job']
            and fit['complete'] and fit['gpu'] == 'NVIDIA H200' and fit['updates'] == 1350
            and fit['metadata']['arm'] == 'B3' and fit['metadata']['objective'] == obj
            and fit['metadata']['teacher'] == read(BASE / key / f'warm_{obj}.json')['sha256'], fit_path)
    require(proof['checkpoints_sha256'] == spec['sha256']
            and proof['inputs_sha256'] == record['sha256'], src)
    raw = replay.read_bundle(FOLDER, spec)
    require(tuple(raw) == replay.EPOCHS and hashlib.sha256(raw[30]).hexdigest() == paired['sha256'], src)
    panel = replay.read_bundle(FOLDER, record)
    require(result['reader_sha256'] == fit['reader_sha256'] == panel['reader_sha256']
            and result['ids'] == panel['ids'] and result['family'] == panel['family']
            and len(set(result['ids'])) == 72 and proof['train_indices'] == panel['train_indices'], src)
    require(tuple(h['epoch'] for h in result['history']) == replay.EPOCHS, src)
    for h in result['history']:
        require(h['tau'] == 1. and h['summary']['n'] == 72
                and h['summary']['parameter_norm_before_clipping'] >= 0, src)
        for k in ('natural', 'standard'):
            a = np.asarray(h[k])
            require(a.shape == (72, len(h['columns'])) and np.isfinite(a).all(), src)
    if not i:
        require(result['parity']['reference_sha256'] == digest(target), target)
        recalculated = replay.compare(result, read(target))
        require(result['parity']['max_abs_difference'] == recalculated['max_abs_difference'], src)
        checks = result['gradient_checks']
        require([g['tau'] for g in checks] == [1., .1]
                and all(0. <= g['l2_error'] <= 1e-5 + 1e-4*g['l2_reference'] for g in checks), src)
    return src, target, dict(sha256=checksum, source=proof, final_checkpoint=paired['sha256'],
                             parity=result.get('parity'), gradients=result['gradient_checks'])


def install():
    checked = read(CHECK)
    stage = read(FOLDER/'manifest.json')
    require(checked['manifest_sha256'] == digest(FOLDER/'manifest.json') == STAGE_HASH
            and stage['stage_job'] == JOB and stage['study'] == STUDY
            and checked['script_sha256'] == digest(Path(replay.__file__))
            and checked['parity'] == 2 and checked['diagnostics'] == 14
            and len(checked['outputs']) == len(stage['fits']) == 16, CHECK)
    reports, todo = {}, []
    for i in (0, *range(11, 18)):
        for obj in ('terminal', 'dense'):
            spec = stage['fits'][f'{i}_B3_{obj}']
            require((spec['index'], spec['objective'], spec['arm']) == (i, obj, 'B3'), spec)
            rel = identity(i)[3] / f'B3_{obj}_nodes.json'
            checksum = checked['outputs'][str(rel if i else Path('parity') / rel)]
            src, dst, reports[str(rel)] = inspect_case(spec, stage['panels'][spec['panel']], checksum)
            if not i:
                continue
            if dst.exists():
                replay.compare(read(src), read(dst))
                reports[str(rel)]['existing_sha256'] = digest(dst)
            else:
                todo.append((src, dst, checksum))
    for src, dst, checksum in todo:
        with tempfile.NamedTemporaryFile(dir=FOLDER) as tmp:
            tmp.write(src.read_bytes())
            tmp.flush()
            require(digest(Path(tmp.name)) == checksum, src)
            os.link(tmp.name, dst)
        require(digest(dst) == checksum, dst)
        print('Installed', dst, flush=True)
    receipt = OUT / f'installation_{JOB}.json'
    if not receipt.exists():
        write_json(receipt, dict(stage_job=JOB, manifest_sha256=STAGE_HASH, validation_sha256=digest(CHECK),
                                 controls=2, installed=len(todo), reports=reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-minutes', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    deadline = time.monotonic() + 60*args.wait_minutes
    print('Waiting for', CHECK, flush=True)
    while not CHECK.is_file() and time.monotonic() < deadline:
        time.sleep(10)
    install()
