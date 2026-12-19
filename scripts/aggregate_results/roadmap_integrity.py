"""Read-only inventory of development evidence. Never import or run a training pipeline."""
import argparse
import collections
import datetime
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


STUDY = 'roadmap_20261212'
SCOPE = {
    'shared': ['context_retention_20261212'],
    'A/C': ['acquisition_motion_20261212', 'acquisition_pusht_20261212', 'independent_lewm_20261212'],
    'neutral': ['acquisition_transfer_20261212', 'acquisition_imitation_20261212',
                'acquisition_imitation_20261212_matched', 'acquisition_warm_20261212',
                'acquisition_crossover_20261212', 'acquisition_content_dev_20261212'],
    'B': ['optimization_pusht_20261212', 'optimization_pusht_rebuilt_20261212',
          'optimization_continue_20261212', 'optimization_continue_rebuilt_20261212',
          'optimization_crossover_20261212', 'optimization_h200_20261212',
          'optimization_continue_h200_20261212', 'pusht_feedback_20261211',
          'pusht_reader_isolation_20261212', 'pusht_learned_comparison_20261212',
          'space_pusht_20261212', 'room_feedback_20261211', 'room_exact_dp_20261212',
          'room_exact_dp_calibrated_20261212', 'room_learned_comparison_20261212',
          'room_reader_quality_20261212', 'room_reader_quality_matched_20261212',
          'room_supervised_continue_20261212'],
    'D': ['room_feedback_density_20261212'],
    'E/F': ['physical_qualification_20261212', 'physical_qualification_resolution_20261212',
            'physical_qualification_slider_20261212', 'door_replication_20261212'],
    'G2': ['room_credit_estimators_20261212'],
    'roadmap': [STUDY],
}

EXPECTED = {
    'A/C': ['acquisition_motion_20261212/summary.json', 'acquisition_motion_20261212/summary_c.json',
            'acquisition_motion_20261212/extensions_summary.json', 'acquisition_pusht_20261212/summary.json',
            'acquisition_pusht_20261212/round_summary.json', 'independent_lewm_20261212/native_results.json'],
    'neutral': ['acquisition_transfer_20261212/summary.json', 'acquisition_imitation_20261212_matched/summary.json',
                'acquisition_warm_20261212/summary.json', 'acquisition_crossover_20261212/summary.json'],
    'B': ['optimization_crossover_20261212/cross_both_omit.json', 'optimization_crossover_20261212/repeatability.json',
          'optimization_pusht_20261212/jobs.json', 'optimization_pusht_20261212/survival.json',
          'optimization_pusht_20261212/objectives_all.json', 'optimization_h200_20261212/cross.json',
          'optimization_h200_20261212/learned/full/summary.json', 'optimization_h200_20261212/space/all.json',
          'optimization_h200_20261212/delay_all.json', 'optimization_h200_20261212/compute_all.json',
          'optimization_h200_20261212/nodes_all.json', 'optimization_h200_20261212/delay-nodes_all.json',
          'optimization_continue_h200_20261212/cross_both_omit.json',
          'room_supervised_continue_20261212/summary.json', 'room_learned_comparison_20261212/summary.json',
          'room_feedback_20261211/deployment.json', 'room_reader_quality_matched_20261212/summary.json'],
    'D': ['room_feedback_density_20261212/summary.json'],
    'E/F': ['physical_qualification_20261212/stations_f1.json', STUDY + '/physical_*.json', STUDY + '/e4_*.json'],
    'G1': [STUDY + '/representations.md', STUDY + '/representation_results.json', STUDY + '/g1_audit.json',
           STUDY + '/vlm/scores.json'],
    'G2': ['room_credit_estimators_20261212/summary.json'],
    'H': [STUDY + '/online_protocol.md', STUDY + '/online_results_*.json'],
}

SOURCE_PREFIXES = ('acquisition_', 'independent_lewm', 'physical_', 'room_', 'roadmap_', 'optimization_pusht',
                   'space_pusht', 'pusht_', 'door_replication', 'door_gripper', 'door_online', 'feedback_experiments')
ROADMAP_PREFIXES = ('acquisition', 'online', 'feedback', 'physical', 'e4_', 'e4-', 'represent',
                    'scalability', 'vlm/', 'neutral', 'optimization', 'g1-', 'g1_',
                    'figures/', 'manuscript.md', 'README.md')
RESTRICTED = re.compile(r'(^|[/_.-])(confirmation|confirm|heldout|held.out|reserved|sealed|test)([/_.-]|$)', re.I)
JOB = re.compile(r'(?<![A-Za-z0-9.])26[0-9]{6}(?![A-Za-z0-9])')
MAX_TEXT = 64 * 1024**2


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def sources(root):
    for name in ('docs/context-retention-for-pretrained-world-models.md', 'requirements.txt',
                 'pyproject.toml', 'torch/cluster.sh', 'torch/room_feedback_xvfb.sh',
                 'src/bounded_memory/evaluation/heuristics/gate.py', 'src/bounded_memory/environments/door_gripper.py'):
        yield root / name
    yield from (root / 'docs').glob('budgeted-memory-world-models-theory*.tex')
    for folder, pattern in [('scripts/aggregate_results', '*.py'), ('scripts/train_scorer', '*.py'),
                            ('scripts/evaluate', '*.py'), ('scripts/prepare_data', '*.py'), ('scripts/encode', '*.py'),
                            ('torch', '*.sbatch'), ('tests/pusht', '*.py'), ('tests/motion_v2', '*.py')]:
        for path in (root / folder).glob(pattern):
            if path.name.removeprefix('test_').startswith(SOURCE_PREFIXES):
                yield path
    for env in ('pusht', 'motion_v2'):
        yield from (root / 'src' / 'bounded_memory' / 'environments' / env).rglob('*.py')


def evidence(root, excluded):
    for area, names in SCOPE.items():
        for name in names:
            folder = root / 'runs' / name
            for base, dirs, files in os.walk(folder, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d != 'integrity'
                                 and not RESTRICTED.search(d) and not (Path(base) / d).is_symlink())
                for filename in sorted(files):
                    p = Path(base) / filename
                    sub = p.relative_to(folder).as_posix()
                    if (p.is_symlink() or RESTRICTED.search(sub) or filename.startswith('.')
                            or (name == STUDY and not sub.startswith(ROADMAP_PREFIXES))):
                        continue
                    if p.suffix in ('.md', '.json', '.log', '.csv', '.tsv'):
                        kind = {'.log': 'log', '.md': 'note'}.get(p.suffix, 'evidence')
                    elif name == STUDY and sub.startswith('figures/') and p.suffix in ('.png', '.pdf'):
                        kind = 'figure'
                    elif p.suffix == '.npz' and ('outcomes' in filename or 'decomposition' in filename):
                        kind = 'derived-array'
                    else:
                        excluded[p.suffix] += 1
                        continue
                    yield p, area, kind


def job_refs(value, in_jobs=False):
    if isinstance(value, dict):
        for k, item in value.items():
            context = in_jobs or 'job' in k.lower() or k in ('array', 'slurm', 'submit')
            if isinstance(item, (dict, list)) or context:
                yield from job_refs(item, context)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)) or in_jobs:
                yield from job_refs(item, in_jobs)
    elif in_jobs and isinstance(value, (str, int)):
        yield from JOB.findall(str(value))


def accounting(ids):
    records, problems = [], []
    for at in range(0, len(ids), 250):
        cmd = ['sacct', '-n', '-X', '-P', '--jobs=' + ','.join(ids[at:at+250]),
               '--format=JobID%50,JobIDRaw%50,State%40,ExitCode,Elapsed,Start,End']
        try:
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=45, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            problems.append('Slurm records unavailable for a batch: ' + type(error).__name__)
            continue
        for line in result.stdout.splitlines():
            fields = line.split('|')
            if len(fields) == 7:
                records.append(fields)
            elif line.strip():
                problems.append('Unparseable accounting line')
    return sorted(records), problems


def add_issue(issues, status, path):
    issues.append(dict(status=status, path=path))


def inventory(root, out):
    ignored = collections.Counter()
    issues, files = [], {}
    jobs = collections.defaultdict(set)
    paths = [(p, 'shared', 'source') for p in sources(root)] + list(evidence(root, ignored))
    for path, area, kind in sorted(paths):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            add_issue(issues, 'missing or linked file', name)
            continue
        ids = set(JOB.findall(path.name))
        try:
            info = path.stat()
            digest = sha(path)
            if not info.st_size:
                add_issue(issues, 'empty at snapshot', name)
            elif path.suffix in ('.md', '.json') and info.st_size <= MAX_TEXT:
                try:
                    text = path.read_text()
                    if path.suffix == '.json':
                        ids.update(job_refs(json.loads(text), path.name == 'jobs.json'))
                    elif kind == 'note':
                        ids.update(JOB.findall(text))
                except (UnicodeError, json.JSONDecodeError):
                    add_issue(issues, 'cannot parse', name)
            elif path.suffix in ('.md', '.json'):
                add_issue(issues, 'hashed only, large text', name)
            after = path.stat()
            if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                add_issue(issues, 'changed during inventory', name)
                continue
        except OSError as err:
            add_issue(issues, type(err).__name__, name)
            continue
        for job in ids:
            jobs[job].add(name)
        files[name] = dict(sha256=digest, bytes=info.st_size, area=area, kind=kind)
    for directory in sum(SCOPE.values(), []):
        if not any(p.startswith('runs/' + directory + '/') for p in files):
            add_issue(issues, 'no inventory entries', 'runs/' + directory)
    expected = {}
    for area, patterns in EXPECTED.items():
        expected[area] = {}
        for pattern in patterns:
            matches = sorted(fnmatch.filter(files, 'runs/' + pattern))
            expected[area][pattern] = matches
            if not matches:
                add_issue(issues, 'expected report absent', 'runs/' + pattern)
    rows, problems = accounting(sorted(jobs))
    found = {record[1] for record in rows} | {record[0].split('_')[0] for record in rows}
    unmatched = sorted(set(jobs) - found)
    status = dict(collections.Counter(row[2] for row in rows))
    manifest = dict(created=stamp(), slurm_job=os.getenv('SLURM_JOB_ID'), python=sys.version.split()[0],
                    files=files, job_references={k: sorted(v) for k, v in jobs.items()},
                    unconfirmed_job_ids=unmatched, accounting_issues=problems, slurm_states=status,
                    expected=expected, issues=issues, excluded_formats=dict(ignored))
    (out / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    header = ['job', 'raw_id', 'state', 'exit_code', 'elapsed', 'start', 'end']
    (out / 'jobs.tsv').write_text(''.join('\t'.join(row)+'\n' for row in [header]+rows))
    counts = collections.Counter(r['kind'] for r in files.values())
    lines = ['# Development evidence inventory', '',
             f"Snapshot {manifest['created']}, Slurm job {manifest['slurm_job']}.",
             '', f"{len(files):,} files with SHA-256 digests. {len(jobs):,} distinct scheduler IDs referenced. "
             f"{len(unmatched)} lack an accounting match. Array references can map to multiple task rows.",
             '', '[Manifest and job provenance](manifest.json) · [Slurm records](jobs.tsv) · [Checksums](SHA256SUMS)',
             '', '## Included files', '', '| Kind | Count |', '|---|---:|']
    lines += [f'| {k} | {v:,} |' for k, v in sorted(counts.items())]
    lines += ['', '## Expected report coverage', '', '| Study | Present | Expected |', '|---|---:|---:|']
    for area, entries in expected.items():
        lines.append(f'| {area} | {sum(bool(v) for v in entries.values())} | {len(entries)} |')
    lines += ['', '## Missing or unverified items', '']
    lines += [f"- {r['status']} — `{r['path']}`" for r in issues] or ['No file-level issues detected.']
    lines += ['- ' + message for message in problems]
    if unmatched:
        lines += ['', 'Unmatched scheduler references', '', ', '.join(unmatched)]
    lines += ['', '## Scheduler states', '', '| State | Records |', '|---|---:|']
    lines += [f'| {k} | {v} |' for k, v in sorted(status.items())]
    lines += ['', 'A completed job can be a test or a failed scientific comparison. '
              'See the individual reports for interpretation. Paths outside the selected development evidence, '
              'datasets, model weights, environment packages and original execution-time source trees '
              'remain unverified. This inventory hashes the current files.']
    (out / 'inventory.md').write_text('\n'.join(lines) + '\n')
    sums = {p: rec['sha256'] for p, rec in files.items()}
    sums.update({p.relative_to(root).as_posix(): sha(p) for p in out.iterdir() if p.is_file()})
    (out / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sorted(sums.items())))
    print('Inventoried', len(files), 'files;', len(issues), 'issues;', len(rows), 'accounting records.')
    print('SHA256SUMS digest', sha(out / 'SHA256SUMS'))


def verify(root, source, out):
    sums = source / 'SHA256SUMS'
    permitted = {p for p in sources(root)}
    permitted.update(p for p, _, _ in evidence(root, collections.Counter()))
    permitted.update(source / name for name in ('manifest.json', 'jobs.tsv', 'inventory.md'))
    failures = []
    entries = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split('  ', 1)
        if not re.fullmatch('[a-f0-9]{64}', digest) or name in entries:
            raise ValueError('Invalid checksum format')
        entries[name] = digest
        path = root / name
        if path not in permitted or path.is_symlink() or path.resolve() != path or not path.is_file():
            add_issue(failures, 'missing, linked or outside scope', name)
        elif digest != sha(path):
            add_issue(failures, 'changed', name)
    if not entries:
        raise ValueError('Empty digest list')
    meta = json.loads((source / 'manifest.json').read_text())
    expected = {p: v['sha256'] for p, v in meta['files'].items()}
    for name in ('manifest.json', 'jobs.tsv', 'inventory.md'):
        path = source / name
        expected[path.relative_to(root).as_posix()] = sha(path)
    if expected != entries:
        add_issue(failures, 'checksum index differs from manifest', str(source.name))
    report = dict(checked=stamp(), slurm_job=os.getenv('SLURM_JOB_ID'), source=source.name,
                  checksum_sha256=sha(sums), checked_files=len(entries), failures=failures)
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify', type=int)
    args = parser.parse_args()
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit():
        raise RuntimeError('Use a Slurm compute allocation')
    root = args.root.resolve()
    base = root / 'runs' / STUDY / 'integrity'
    if base.resolve() != base:
        raise ValueError('Unexpected output symlink')
    out = base / job
    out.mkdir(parents=True, exist_ok=False)
    if args.verify is None:
        inventory(root, out)
    else:
        verify(root, base / str(args.verify), out)


if __name__ == '__main__':
    main()
