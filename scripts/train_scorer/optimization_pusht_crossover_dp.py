"""PushT B2b exact expected risk at fixed temperature, starting from an independent B0 choice."""
import fcntl
import json
import math
import time

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht_crossover as X
from scripts.train_scorer.optimization_pusht_warm import digest, write_json

C, F, DP = X.C, X.F, X.DP
B = C.B


def pilot(model, d, costs, rows, actor):
    generator = torch.Generator().manual_seed(actor)
    opt = torch.optim.AdamW(model.parameters(), lr=DP.LR, weight_decay=DP.DECAY)
    for step, batch in enumerate(rows[torch.randperm(len(rows), generator=generator)].split(DP.BATCH)):
        then = time.monotonic()
        opt.zero_grad(set_to_none=True)
        value = B.risk(model, d, costs, batch, True, 1.).mean()
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        print('Benchmark only', step, value.item(), norm.item(), 'seconds', time.monotonic() - then)
        if step == 4:
            return


def run_start(args):
    root, out, directory, data, d, ids, dev, meta, warm, teacher, _, key = X.setup(args)
    device = d['q'].device
    rows = torch.as_tensor(ids, device=device)
    val = torch.as_tensor(dev, device=device)
    marker = torch.as_tensor(data['marker'][dev], device=device)
    costs = DP.tables(directory, data, device)
    model = F.R.Scorer().to(device)
    model.load_state_dict(C.load_model(warm))
    print('Verified', key, args.start, teacher['sha256'], device, meta['cpus'])
    if args.mode == 'pilot':
        return pilot(model, d, costs, rows, args.actor)
    if (device.type == 'cuda') != (args.mode == 'gpu') or len(rows) % DP.BATCH:
        raise ValueError('Unexpected training or evaluation device, or incomplete batch')
    if args.mode == 'gpu':
        meta.update(gpu=torch.cuda.get_device_name(), cuda=str(torch.version.cuda),
                    updates=DP.EPOCHS * (len(rows) // DP.BATCH),
                    table_calls=sum(math.comb(t-F.P.R+1, 2)*int((data['q'][ids] >= t).sum())
                                    for t in costs))
        if 'H200' not in meta['gpu']:
            raise RuntimeError('Use H200 throughout the crossover')
    else:
        torch.set_num_threads(teacher['cpus'])
        meta.update(cpus=torch.get_num_threads())
    for obj in (X.alternate(args.start), args.start):
        name = f'B3_{obj}'
        report = out / (name + '.json')
        with (root / (name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == 'gpu':
                B.train(model, root, out, meta, d, costs, rows, val, marker, 'B3', obj, warm)
                torch.cuda.empty_cache()
            dp = json.loads(report.read_text())
            if not (dp['complete'] and dp['updates'] == 1350 and 'H200' in dp['gpu']
                    and dp['metadata']['teacher'] == teacher['sha256']
                    and dp['metadata']['objective'] == obj and dp['metadata']['arm'] == 'B3'
                    and all(meta[k] == dp[k] for k in (*X.KEYS, 'ids', 'family', 'start'))
                    and len(dp['history']) == 31 and all(h['tau'] == 1. for h in dp['history'])):
                raise ValueError(f'Invalid DP receipt for {name}')
            if args.mode == 'gpu':
                continue
            path = root / name / 'epoch_30.pt'
            original = C.load_model(warm)
            epoch_zero = C.load_model(root / name / 'epoch_00.pt')
            if epoch_zero.keys() != original.keys() or any(
                    not torch.equal(epoch_zero[k], original[k]) for k in original):
                raise ValueError(f'Initial tensors differ from B0 for {name}')
            model.load_state_dict(C.load_model(path))
            model.eval()
            final = C.evaluate(model, data, d, costs, dev)
            diff = np.abs(np.asarray(final) - np.asarray(dp['final']))
            write_json(out / f'{name}_cpu.json', dict(
                **meta, arm='B3', objective=obj, teacher=teacher['sha256'],
                sha256=digest(path), source_sha256=digest(report), final=final,
                max_greedy_diff=diff[:, -1].max().item(), complete=True))
            print(name, 'verified initial tensors, CPU vs GPU max greedy difference', diff[:, -1].max())


def run(args):
    run_start(args)
    if args.mode != 'pilot':
        args.start = X.alternate(args.start)
        torch.cuda.empty_cache()
        run_start(args)


if __name__ == '__main__':
    parser = X.parser()
    parser.add_argument('--mode', choices=('pilot', 'gpu', 'score'), required=True)
    run(parser.parse_args())
