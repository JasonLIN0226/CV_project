"""Reproduce and monitor PushT reports on synced development JSON, one GPU type per process."""
import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[env] = '1'

import numpy as np

from scripts.aggregate_results import optimization_pusht as stats
from scripts.aggregate_results import optimization_pusht_continue as ce
from scripts.aggregate_results import optimization_pusht_detail as detail
from scripts.aggregate_results import pusht_learned_comparison as learned
from scripts.aggregate_results import space_pusht as space


RUNS = ROOT / 'runs'
BASE = RUNS / 'optimization_pusht_20261212'
MORE = RUNS / 'optimization_continue_20261212'
B_REDO = RUNS / 'optimization_pusht_rebuilt_20261212'
C_REDO = RUNS / 'optimization_continue_rebuilt_20261212'
SPACE = RUNS / 'space_pusht_20261212'
LEARN = RUNS / 'pusht_learned_comparison_20261212'
OUT = RUNS / 'roadmap_20261212' / 'local_reports' / 'l40s'
GPU = 'NVIDIA L40S'
SEEDS = (17, 29, 43)
VARIANTS = ('v5b', 'v5c')
JOBS = {
    'cross': [26368990, 26373662], 'nodes_all': [26369801, 26373663],
    'compute_all': [26369809, 26373664], 'delay_first': [26373430],
    'delay-nodes_first': [26373433], 'delay_all': [26373666], 'delay-nodes_all': [26373669],
    'space_all': [26414769], 'learned_full': [26419571],
    'interim_both_rebuilt': [26423290], 'cross_both_omit': [26423329],
    'cross_both_rebuilt': [26423330],
}
ARCHIVES = {
    'first': BASE/'first.json', 'compute_first': BASE/'compute_first.json',
    'nodes_first': BASE/'nodes_first.json', 'space_first': SPACE/'first.json',
    'learned_interim': LEARN/'interim/summary.json', 'first_both': MORE/'first_both.json',
    'interim_both_omit': MORE/'interim_both_omit.json',
}


def use_h200():
    global BASE, MORE, OUT, GPU, JOBS, ARCHIVES
    BASE = RUNS / 'optimization_h200_20261212'
    MORE = RUNS / 'optimization_continue_h200_20261212'
    OUT = OUT.parent / 'h200'
    GPU = 'NVIDIA H200'
    JOBS = {
        'first_both': [], 'nodes_first': [], 'interim_both_omit': [],
        'delay_first': [], 'delay-nodes_first': [],
        'space_all': [26431550], 'cross_both_omit': [26431552],
        **{k: [26431245] for k in ('cross', 'compute_all', 'nodes_all', 'delay_all', 'delay-nodes_all')},
    }
    ARCHIVES = {
        'first': BASE/'first.json', 'compute_first': BASE/'compute_first.json',
        'space_first': BASE/'space/first.json',
    }


def deps(name, variants=VARIANTS):
    if name.startswith('learned_'):
        for v, s in itertools.product(variants, SEEDS):
            base = RUNS/'pusht_baselines_20261204'/v/f'seed_{s}'
            for arm in ('controls', *learned.SELECTORS, 'pacc_recurrent'):
                yield base / f'{arm}.json'
            for k in ('training', 'episodes'):
                yield RUNS/'matched_targets_20261210/pusht'/v/f'seed_{s}'/f'{k}.json'
            for k in ('warm_terminal', 'objective_terminal_current_risk'):
                yield BASE/v/f'reader_{s}'/f'actor_{s}'/f'{k}.json'
            if s != 43 or name == 'learned_full':
                yield BASE/v/f'reader_{s}'/f'actor_{s}'/'B3_terminal.json'
        return
    readers = SEEDS[:1] if 'first' in name else SEEDS[:2] if 'interim' in name else SEEDS
    for v, r, a, obj in itertools.product(variants, readers, SEEDS, ('terminal', 'dense')):
        key = Path(v)/f'reader_{r}'/f'actor_{a}'
        if '_both' in name:
            b, c = BASE, MORE
            if (v, r, a, obj) == ('v5c', 29, 17, 'terminal'):
                if name.endswith('omit'):
                    continue
                if name.endswith('rebuilt'):
                    yield BASE/key/'warm_terminal.json'
                    b, c = B_REDO, C_REDO
            yield b/key/f'warm_{obj}.json'
            yield c/key/f'B0_more_{obj}.json'
            for m in ('B3', 'B4'):
                yield b/key/f'{m}_{obj}.json'
                yield c/key/f'{m}_{obj}_cpu.json'
            continue
        yield BASE/key/f'warm_{obj}.json'
        if name.startswith('space_'):
            yield SPACE/v/f'reader_{r}'/f'actor_{a}.json'
            arms = ['B1', 'B3', 'B4']
        elif name.startswith('compute_'):
            arms = ['compute', 'B1', 'B3']
        elif name.startswith('delay-nodes_'):
            arms = ['B1', 'delay_increasing', 'delay_shuffled']
        elif name.startswith('delay_'):
            arms = ['delay_' + k for k in detail.DELAYS]
        else:
            arms = detail.ARMS
        suffix = '_nodes' if 'nodes_' in name else ''
        for m in arms:
            yield BASE/key/f'{m}_{obj}{suffix}.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def dump(path, obj):
    write(path, (json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + '\n').encode())


def compare(x, y, key=''):
    if isinstance(x, dict):
        if set(x) != set(y):
            raise ValueError(f'Archive schema differs at {key}: {set(x)^set(y)}')
        return max((compare(x[k], y[k], key + '/' + k) for k in x), default=0.)
    if isinstance(x, list):
        if len(x) != len(y):
            raise ValueError(f'Archive length differs at {key}')
        return max((compare(a, b, key) for a, b in zip(x, y)), default=0.)
    if isinstance(x, float):
        if not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f'Archive differs at {key}: {x} versus {y}')
        return abs(x-y)
    if x != y:
        raise ValueError(f'Archive differs at {key}: {x} versus {y}')
    return 0.


def invoke(module, *params):
    previous = sys.argv
    try:
        sys.argv = [module.__file__, *map(str, params)]
        with contextlib.redirect_stdout(io.StringIO()):
            module.main()
    finally:
        sys.argv = previous


def render(name, tmp):
    for root in (BASE, MORE, B_REDO, C_REDO, SPACE):
        folder = tmp/root.name
        folder.mkdir()
        for v in VARIANTS:
            if (root/v).is_dir():
                (folder/v).symlink_to(root/v, target_is_directory=True)
    base = tmp/BASE.name
    if name.startswith('space_'):
        stage = name.split('_')[1]
        output = tmp/SPACE.name
        extra = ['--reference', base] if GPU == 'NVIDIA H200' else []
        invoke(space, '--out', output, '--name', stage, '--readers', *(SEEDS if stage == 'all' else [17]), *extra)
        return output/f'{stage}.json', output/f'{stage}.md'
    if name.startswith('learned_'):
        stage = name.split('_')[1]
        invoke(learned, stage, '--reference', BASE, '--destination', tmp/LEARN.name)
        out = tmp/LEARN.name/stage
        return out/'summary.json', out/'README.md'
    if '_both' in name:
        args = name.split('_')
        output = tmp/MORE.name
        invoke(ce, '--stage', args[0], '--objective', 'both', '--base-out', base, '--out', output,
               '--exception', args[2] if len(args) > 2 else 'strict')
    else:
        output = base
        if name in ('first', 'cross'):
            invoke(stats, '--out', base, *(['--full'] if name == 'cross' else []))
        else:
            kind, stage = name.split('_')
            invoke(detail, '--out', base, '--kind', kind, *(['--first'] if stage == 'first' else []))
    return output/f'{name}.json', output/f'{name}.md'


def sources(name):
    paths = sorted(set(deps(name)))
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file() or not p.stat().st_size]
    return paths, missing


def publish(name, src, md):
    if name.startswith('space_'):
        destination = BASE/'space' if GPU == 'NVIDIA H200' else SPACE
    elif name.startswith('learned_'):
        destination = LEARN/name.split('_')[1]
    elif '_both' in name:
        destination = MORE
    else:
        destination = BASE
    body = md.read_text()
    if name.startswith('learned_'):
        body = body.replace(os.path.relpath(LEARN/'protocol.md', md.parent), '../protocol.md')
    if '_both' in name:
        target = RUNS/'optimization_continue_20261212/protocol.md'
        body = body.replace('](protocol.md)', '](' + os.path.relpath(target, destination) + ')')
    outputs = {destination/md.name: body.encode(), destination/src.name: src.read_bytes()}
    for p, data in outputs.items():
        if p.exists() and p.read_bytes() != data:
            raise FileExistsError(f'Refusing to replace {p}')
    for p, data in outputs.items():
        write(p, data)
    return {str(p.relative_to(ROOT)):digest(p) for p in outputs}


def build(name, paths):
    files = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    for p in paths:
        if p.is_relative_to(BASE) or p.is_relative_to(B_REDO):
            hardware = json.loads(p.read_text()).get('gpu')
            if hardware is not None and hardware != GPU:
                raise ValueError(f'Wrong GPU for {p.name}: {hardware}')
    with tempfile.TemporaryDirectory(prefix='cv-pusht-') as t:
        src, md = render(name, Path(t))
        result = json.loads(src.read_text())
        folder = OUT / ('checks' if name in ARCHIVES else 'reports') / name
        body = md.read_text()
        if name.startswith('learned_'):
            target = LEARN/'protocol.md'
            body = body.replace(os.path.relpath(target, md.parent), os.path.relpath(target, folder))
        if '_both' in name:
            protocol = RUNS/'optimization_continue_20261212/protocol.md'
            body = body.replace('](protocol.md)', '](' + os.path.relpath(protocol, folder) + ')')
        if name.startswith('space_'):
            body = body.replace(f']({src.name})', '](summary.json)')
        if '_both' in name:
            body = body.replace(f']({src.name})', '](summary.json)')
        receipt = dict(inputs=files, jobs=JOBS.get(name, []))
        if name in ARCHIVES:
            original = json.loads(ARCHIVES[name].read_text())
            current = result.copy()
            for k in ('job',):
                original.pop(k, None)
                current.pop(k, None)
            if name == 'learned_interim' and 'reference' not in original and current.get('reference') == BASE.name:
                current.pop('reference')
            receipt.update(archive=str(ARCHIVES[name].relative_to(ROOT)), sha256=digest(ARCHIVES[name]),
                           max_difference=compare(current, original))
        if any(digest(p) != files[str(p.relative_to(ROOT))] for p in paths):
            raise RuntimeError('Input changed while aggregating')
        write(folder/'summary.json', src.read_bytes())
        write(folder/'README.md', body.encode())
        receipt['summary_sha256'] = digest(folder/'summary.json')
        receipt['report_sha256'] = digest(folder/'README.md')
        moved = OUT.parent/'transfers.json'
        if JOBS.get(name) and moved.is_file() and set(JOBS[name]) <= set(json.loads(moved.read_text())['local']):
            receipt['published'] = publish(name, src, md)
        dump(folder/'receipt.json', receipt)
    return dict(state='matched' if name in ARCHIVES else 'complete', path=str(folder.relative_to(OUT)),
                max_difference=receipt.get('max_difference'))


def preview():
    if any(not p.is_file() for p in deps('cross', ('v5b',))):
        return
    table = {obj: stats.summarize(BASE/'v5b', SEEDS, obj) for obj in ('terminal', 'dense')}
    if not all(t['hardware'][0] == 'NVIDIA L40S' for t in table.values()):
        raise ValueError('Preview must use the original device')
    if all(p.is_file() for p in deps('space_all', ('v5b',))):
        draws = np.random.default_rng(space.BOOT_SEED).integers(0, 32, (space.N_BOOT, 32))
        table['space'] = space.summarize(SPACE, 'v5b', SEEDS, draws)
    dump(OUT/'preview_clean_only.json', table)


def run():
    if os.getenv('SLURM_JOB_ID') or not __debug__:
        raise RuntimeError('Run locally with Python assertions enabled')
    records = {}
    for name in (*ARCHIVES, *JOBS):
        paths, missing = sources(name)
        if missing:
            records[name] = dict(state='waiting', missing=missing)
        else:
            records[name] = build(name, paths)
        print(name, records[name]['state'], len(missing), flush=True)
    if not all(records[k]['state'] == 'matched' for k in ARCHIVES):
        raise ValueError('Archive checks incomplete')
    if GPU == 'NVIDIA L40S':
        preview()
    job_ids = sorted(set(itertools.chain.from_iterable(JOBS.values())))
    result = dict(python=sys.version.split()[0], numpy=np.__version__, commands=JOBS,
                  gpu=GPU, checks=records, complete_job_ids=[j for j in job_ids
                  if all(records[n]['state'] == 'complete' for n in JOBS if j in JOBS[n])])
    dump(OUT/'status.json', result)
    lines = [f'# {GPU} PushT reports on the Mac', '',
             'Each report uses a single training platform. The [status file](status.json) lists every missing input. '
             'Job numbers identify the original tasks. Only aggregation runs here. '
             'A job that produces multiple reports is complete once all of its reports pass.',
             '', '| Report | Slurm jobs | Local status |', '|---|---|---|']
    for n, ids in JOBS.items():
        row = records[n]
        display = (f"[Complete]({row['path']}/README.md)" if 'path' in row else
                   f"Waiting for {len(row['missing'])} JSON inputs")
        lines.append(f"| {n} | {', '.join(map(str, ids)) or 'Interim'} | {display} |")
    lines += ['', '## Reproduction checks', '',
              'Compare all scientific JSON fields to the archived first or interim result with absolute '
              'and relative tolerance 1e−10. Exclude the top-level job ID and the later reference directory annotation.',
              '', '| Control | Maximum absolute difference |', '|---|---:|']
    for n in ARCHIVES:
        row = records[n]
        lines.append(f"| [{n}]({row['path']}/README.md) | {row['max_difference']:.4g} |")
    if (OUT/'preview_clean_only.json').exists():
        lines += ['', '[Clean-only preview](preview_clean_only.json) uses the complete clean grid. '
                  'It cannot replace the two-rendering Slurm reports.']
    if GPU == 'NVIDIA L40S':
        lines += ['', 'Jobs 26423326 and 26423327 verify private checkpoints. Job 26423328 scores them. '
                  'They require the original model files and remain separate from this JSON-only workflow.']
    lines += ['',
              'Run from the repository root with the following command. Add `--watch` to process newly synced inputs.',
              '', '```bash', '~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/roadmap_l40s_local.py'
              + (' --h200' if GPU == 'NVIDIA H200' else ''),
              '```']
    write(OUT/'README.md', ('\n'.join(lines) + '\n').encode())
    return all(records[n]['state'] == 'complete' for n in JOBS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h200', action='store_true')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    options = parser.parse_args()
    if options.h200:
        use_h200()
    if options.interval < 1:
        parser.error('Positive wait interval required')
    try:
        paths = set(itertools.chain.from_iterable(deps(n) for n in (*JOBS, *ARCHIVES)))
        paths.add(OUT.parent/'transfers.json')
        def signature():
            return sorted((p, p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file())
        while True:
            before = signature()
            if run() or not options.watch:
                break
            while signature() == before:
                time.sleep(options.interval)
    except KeyboardInterrupt:
        return


if __name__ == '__main__':
    main()
