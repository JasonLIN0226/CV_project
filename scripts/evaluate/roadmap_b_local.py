"""Replay the original B training-panel diagnostics on CPU, with a parity gate."""
import argparse
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate.optimization_pusht_nodes import B, EPOCHS, F, panel
from scripts.prepare_data.roadmap_b_local import BASE, EXPORT, STUDY, identity
from scripts.train_scorer.optimization_pusht_warm import digest, write_json


OUT = Path('runs/roadmap_20261212/local_reports/nodes')
THRESHOLDED = ('wrong_mass', 'confident_mass', 'previous_recovered', 'previous_original_best',
               'initial_recovered', 'initial_original_best')


def read_bundle(folder, record):
    path = folder / record['file']
    if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
        raise ValueError(f'Incomplete or changed bundle {path}')
    return torch.load(path, weights_only=True, map_location='cpu')


def gradient_check(model, data, mixed, tau):
    d = data['d']
    eligible = torch.argsort(d['q'], stable=True)
    rows = eligible[d['q'][eligible] > F.FIRST][:2]
    if len(rows) != 2:
        raise ValueError('Need two multi-decision episodes for the gradient check')
    costs = {t: v for t, v in data['costs'].items() if t <= int(d['q'][rows].max())}
    risk = B.risk(model, d, costs, rows, mixed, tau)
    expected = torch.autograd.grad(risk.mean(), tuple(model.parameters()))
    stats, _ = panel(model, d, costs, rows, data['marker'][rows], mixed, tau, parameter_gradient=True)
    baseline = torch.tensor(stats['initial'])
    target = baseline[:, 0]
    if mixed:
        target = torch.where(d['q'][rows] == F.FIRST, target, baseline[:, :2].mean(1))
    torch.testing.assert_close(risk.detach(), target, atol=3e-6, rtol=1e-5)
    actual = torch.cat([p.grad.flatten() for p in model.parameters()])
    reference = torch.cat([g.flatten() for g in expected])
    delta = (reference - actual).norm().item()
    scale = reference.norm().item()
    if not np.isfinite(delta) or delta > 1e-5 + 1e-4 * scale:
        raise ValueError(f'Parameter gradient check failed at tau={tau}: {delta=} {scale=}')
    return dict(tau=tau, rows=rows.tolist(), l2_error=delta, l2_reference=scale,
                max_abs_error=float((actual-reference).abs().max()))


def compare(report, ref):
    for field in ('ids', 'family', 'variant', 'reader', 'actor', 'reader_sha256', 'train', 'validation'):
        if report[field] != ref[field]:
            raise ValueError(f'Mismatched CPU control {field}')
    maxima = {}

    def check(key, x, y, atol=1e-4, rtol=3e-4):
        if x is None and y is None:
            return
        a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=False, err_msg=key)
        maxima[key] = max(maxima.get(key, 0.), float(np.max(np.abs(a-b))))

    for h, old in zip(report['history'], ref['history'], strict=True):
        if list(h['columns']) != old['columns']:
            raise ValueError('Mismatched CPU control columns')
        for key in ('epoch', 'tau', 'delay'):
            if h[key] != old[key]:
                raise ValueError(f'Mismatched CPU control {key}')
        for key in ('initial', 'natural', 'standard', 'evidence'):
            check(key, h[key], old[key])
        for delay, record in h['by_delay'].items():
            for key, value in record.items():
                check('delay_'+key, value, old['by_delay'][delay][key])
        for key, value in h['summary'].items():
            base = old['summary'][key]
            if key in THRESHOLDED or key == 'wrong_rate':
                # Tiny FP32 changes near a hard decision boundary can flip individual nodes.
                scale = 1 if key == 'wrong_rate' else old['summary']['visits']
                check(key+'_fraction', value/scale, base/scale, atol=.001, rtol=0)
            else:
                check(key, value, base)
    return dict(reference_job=ref['job'], max_abs_difference=maxima)


def replay(folder, manifest, spec, parity):
    variant, seed, actor, key = identity(spec['index'])
    arm, obj = spec['arm'], spec['objective']
    name = f'{arm}_{obj}'
    filename = name+'_nodes.json'
    target = (OUT / 'parity' if parity else OUT) / key / filename
    fit = BASE / key / (name+'.json')
    if digest(fit) != spec['receipt_sha256']:
        raise ValueError(f'Changed fit receipt {fit}')
    rec = manifest['panels'][spec['panel']]
    data = read_bundle(folder, rec)
    weights = read_bundle(folder, spec)
    wm = data['reader_sha256']
    if wm != json.loads(fit.read_text())['reader_sha256'] or wm != rec['reader_sha256']:
        raise ValueError('World-model digest mismatch')
    if len(set(data['ids'])) != 72 or not np.all(np.unique(data['family'], return_counts=True)[1] == 3):
        raise ValueError('Incomplete training panel')
    proof = dict(stage_job=manifest['stage_job'], inputs_sha256=rec['sha256'],
                 checkpoints_sha256=spec['sha256'], fit_sha256=spec['receipt_sha256'],
                 fit_job=spec['fit_job'], arm=arm, objective=obj, train_indices=data['train_indices'])
    if target.exists():
        report = json.loads(target.read_text())
        if report['source'] != proof or [v['epoch'] for v in report['history']] != list(EPOCHS):
            raise ValueError(f'Existing receipt does not match {target}')
        if parity:
            compare(report, json.loads((BASE / key / filename).read_text()))
        return target
    print('Starting', name, key, flush=True)
    start = time.monotonic()
    rows = torch.arange(72)
    model = F.R.Scorer().eval()
    history, checks = [], []
    initial = previous = None
    for epoch in EPOCHS:
        state = torch.load(io.BytesIO(weights[epoch]), map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        mixed = obj == 'dense'
        tau = B.temperature(arm, max(epoch-1, 0))
        if epoch == 0 and parity:
            for probe in (1., .1):
                checks.append(gradient_check(model, data, mixed, probe))
            print('Gradient controls', checks, flush=True)
        stats, snapshot = panel(model, data['d'], data['costs'], rows, data['marker'],
                                mixed, tau, previous, initial, parameter_gradient=True)
        if initial is None:
            initial = snapshot
        previous = snapshot
        history.append(dict(epoch=epoch, tau=tau, **stats))
        print(name, key, epoch, round(time.monotonic()-start, 2), flush=True)
    report = dict(variant=variant, reader=seed, actor=actor, reader_sha256=wm, train=2880,
                  validation=96, torch=str(torch.__version__), host=platform.node(), job=None,
                  cpus=torch.get_num_threads(), device='cpu', source=proof, gradient_checks=checks,
                  history=history, ids=data['ids'], family=data['family'], seconds=time.monotonic()-start)
    if parity:
        reference = BASE / key / filename
        report['parity'] = compare(report, json.loads(reference.read_text()))
        report['parity']['reference_sha256'] = digest(reference)
        print('Parity passed', report['parity'], flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, report)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage_job', type=int)
    parser.add_argument('--threads', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--parity-key', type=int, default=0, choices=range(18))
    parser.add_argument('--wait-hours', type=float, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    folder = EXPORT / str(args.stage_job)
    deadline = time.monotonic() + 3600 * args.wait_hours
    pending = None
    while True:
        path = folder / 'manifest.json'
        if path.exists():
            manifest = json.loads(path.read_text())
            entries = list(manifest['panels'].values()) + list(manifest['fits'].values())
            missing = [r['file'] for r in entries if not (folder / r['file']).is_file()
                       or (folder / r['file']).stat().st_size != r['bytes']]
        else:
            missing = ['manifest.json']
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Missing inputs from {folder}: {missing}')
        if pending != missing:
            print(f'Waiting for {folder}: {missing}', flush=True)
            pending = missing
        time.sleep(15)
    if manifest['study'] != STUDY or int(manifest['stage_job']) != args.stage_job:
        raise ValueError('Unexpected staging job')
    fits = list(manifest['fits'].values())
    controls = [r for r in fits if r['index'] == args.parity_key]
    others = [r for r in fits if r['index'] != args.parity_key]
    if not controls or {r['objective'] for r in controls} != {'terminal', 'dense'}:
        raise ValueError('Need paired CPU controls')
    checksums = {}
    for r in controls + others:
        path = replay(folder, manifest, r, r['index'] == args.parity_key)
        checksums[str(path.relative_to(OUT))] = digest(path)
    write_json(OUT / f'validated_{args.stage_job}.json',
               dict(manifest_sha256=digest(folder / 'manifest.json'), parity=len(controls),
                    diagnostics=len(others), outputs=checksums, script_sha256=digest(Path(__file__))))
    print('Validated', len(controls), 'controls and', len(others), 'new diagnostics')


if __name__ == '__main__':
    main()
