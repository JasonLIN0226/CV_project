"""Temperature and initialization factorial for the two-slot PushT graph."""
import fcntl
import json
import math
import time

import numpy as np
import torch

from scripts.train_scorer import pusht_exact_dp as DP
from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer.optimization_pusht_warm import digest, load, parse, write_json


def temperature(arm, epoch):
    return max(.1, 10. ** (-epoch / 29)) if arm in ('B2', 'B4') else 1.


def weights(q, t, mixed):
    if not mixed:
        return (q == t).float()
    return ((q == t) * torch.where(q > F.FIRST, .5, 1.)
            + (q > t) * .5 / (q - F.FIRST).clamp_min(1))


def scores(model, d, rows, t):
    i, j, idx, branch = DP.geometry(t, rows.device)
    x = F.features(d, rows, torch.full_like(rows, t), idx.expand(len(rows), -1))
    return F.all_logits(model, x, i, j), branch


def risk(model, d, costs, rows, mixed, tau):
    q = d['q'][rows]
    future = 0.
    for t in sorted(costs, reverse=True):
        logits, branch = scores(model, d, rows, t)
        p = (logits / tau).softmax(-1)
        post = costs[t][rows] * weights(q, t, mixed)[:, None] + future
        future = (p * post[:, branch]).sum(-1)
    return future[:, 0]


def capture(model, d, costs, sample, mixed):
    rows = sample.clone()
    tau = torch.ones((), device=rows.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            risk(model, d, costs, rows, mixed, tau).mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        value = risk(model, d, costs, rows, mixed, tau).mean()
        value.backward()

    def backward(batch, kappa):
        rows.copy_(batch)
        tau.fill_(kappa)
        graph.replay()
        return value
    return backward


@torch.no_grad()
def evaluate(model, d, costs, rows, marker, kappa):
    q = d['q'][rows]
    n = len(rows)
    device = rows.device
    temps = torch.tensor([kappa, 1., .3, .1], device=device)
    mass = torch.ones((n, 1, 5), device=device)
    total = torch.zeros((n, 5, 3), device=device)
    error = torch.zeros((), device=device)
    for t in range(F.FIRST, int(q.max())+1):
        logits, branch = scores(model, d, rows, t)
        soft = (logits[..., None] / temps).softmax(-2)
        hard = torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.)
        weighted = torch.cat((soft, hard[..., None]), -1) * mass[:, :, None, :]
        price = costs[t][rows]
        mass = torch.zeros((n, price.shape[1], 5), device=device)
        mass.scatter_add_(1, branch.view(1, -1, 1).expand(n, -1, 5), weighted.flatten(1, 2))
        error = torch.maximum(error, (mass.sum(1) - 1).abs().max())
        i, j = F.pairs(t-F.P.R+1, device)
        hits = marker[:, i] | marker[:, j]
        boundary = (q == t).float()[:, None]
        values = torch.stack((price*boundary, price*((q > t)/(q-F.FIRST).clamp_min(1))[:, None],
                              hits*boundary), -1)
        total += torch.bmm(mass.transpose(1, 2), values)
    if not torch.isfinite(total).all() or error.item() > 2e-5:
        raise ArithmeticError('Occupancy normalization failed')
    return total


def train(model, root, out, meta, d, costs, rows, val, marker, arm, objective, warm):
    mixed = objective == 'dense'
    name = arm + '_' + objective
    prefix = root / name
    prefix.mkdir(exist_ok=True)
    report = out / (name + '.json')
    if report.exists() and json.loads(report.read_text()).get('complete'):
        print('Already complete', name)
        return
    actor = meta['actor']
    torch.manual_seed(actor)
    model.load_state_dict(F.R.Scorer().state_dict())
    if arm in ('B3', 'B4'):
        model.load_state_dict(torch.load(warm, weights_only=True, map_location='cpu'))
    opt = torch.optim.AdamW(model.parameters(), lr=DP.LR, weight_decay=DP.DECAY)
    saved = prefix / 'resume.pt'
    history = []
    metadata = dict(arm=arm, objective=objective, actor=actor, predictor=meta['reader_sha256'],
                    version=meta['variant'], teacher=digest(warm) if arm in ('B3', 'B4') else None)
    if saved.exists():
        ck = torch.load(saved, map_location='cpu', weights_only=True)
        if ck['metadata'] != metadata:
            raise RuntimeError('Mismatched resume')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        history = ck['history']
    def save(epoch, tau, training):
        F.atomic_save(model.state_dict(), prefix / f'epoch_{epoch:02d}.pt')
        vals = torch.cat([evaluate(model, d, costs, batch, marker[k:k+len(batch)], tau)
                          for k, batch in zip(range(0, len(val), 32), val.split(32))])
        arr = vals.cpu().numpy()
        record = dict(epoch=epoch, tau=tau, mean=arr.mean(0).tolist(), **training)
        if epoch == 0:
            record['episodes'] = arr.tolist()
        history.append(record)
        F.atomic_save(dict(metadata=metadata, model=model.state_dict(), optimizer=opt.state_dict(),
                           history=history), saved)
        print(name, 'epoch', epoch, 'temp', round(tau, 3), 'greedy', record['mean'][-1],
              'seconds', training.get('seconds', 0), flush=True)
        return arr
    if not history:
        save(0, 1., {})
    forward = capture(model, d, costs, rows[:DP.BATCH], mixed)
    for epoch in range(len(history)-1, DP.EPOCHS):
        tau = temperature(arm, epoch)
        gen = torch.Generator().manual_seed(actor + 1000*epoch)
        order = torch.randperm(len(rows), generator=gen).to(rows.device)
        total = torch.zeros(2, device=rows.device)
        torch.cuda.synchronize()
        start = time.monotonic()
        for batch in rows[order].split(DP.BATCH):
            value = forward(batch, tau)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += torch.stack((value.detach(), norm)) * len(batch)
        mean_loss, grad = (total/len(rows)).tolist()
        if not math.isfinite(mean_loss+grad):
            raise FloatingPointError('Unstable update')
        save(epoch+1, tau, dict(train=mean_loss, grad=grad, seconds=time.monotonic()-start))
    del forward
    result = torch.cat([evaluate(model, d, costs, batch, marker[k:k+len(batch)], history[-1]['tau'])
                        for k, batch in zip(range(0,len(val),32), val.split(32))])
    for dense in (False, True):
        predicted = result[:, 1, 0]
        if dense:
            predicted = torch.where(d['q'][val] > F.FIRST, result[:, 1, :2].mean(-1), predicted)
        with torch.inference_mode():
            reference = torch.cat([DP.risk(model, d, costs, batch, dense) for batch in val.split(16)])
        torch.testing.assert_close(predicted, reference, atol=2e-5, rtol=1e-5)
    write_json(report, dict(**meta, metadata=metadata, history=history, final=result.tolist(),
                            seconds=sum(r.get('seconds', 0.) for r in history), complete=True))


def main():
    parser = parse()
    parser.add_argument('--arms', nargs='+', default=['B1', 'B2', 'B3', 'B4'],
                        choices=('B1','B2','B3','B4'))
    parser.add_argument('--objectives', nargs='+', default=['terminal', 'dense'], choices=('terminal','dense'))
    args = parser.parse_args()
    root, out, directory, data, d, ids, dev, meta = load(args)
    device = d['q'].device
    if device.type != 'cuda' or len(ids) % DP.BATCH:
        raise RuntimeError('Need a CUDA worker and full training batches')
    rows = torch.as_tensor(ids, device=device)
    val = torch.as_tensor(dev, device=device)
    marker = torch.as_tensor(data['marker'][dev], device=device)
    meta.update(gpu=torch.cuda.get_device_name(), cuda=str(torch.version.cuda),
                ids=data['id'][dev].tolist(), family=data['family'][dev].tolist(),
                evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                columns=['terminal', 'early', 'retention'], updates=1350,
                table_calls=sum(math.comb(t-F.P.R+1,2)*int((data['q'][ids]>=t).sum())
                                for t in range(F.FIRST,int(data['q'][ids].max())+1)))
    costs = DP.tables(directory, data, device)
    print('Verified', meta['gpu'], meta['torch'], meta['table_calls'], meta['reader_sha256'])
    for objective in args.objectives:
        warm = root / f'warm_{objective}.pt'
        for arm in args.arms:
            if arm in ('B3','B4'):
                teacher = json.loads((out / f'warm_{objective}.json').read_text())
                assert teacher['reader_sha256'] == meta['reader_sha256'] and digest(warm) == teacher['sha256']
            with (root / f'{arm}_{objective}.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                model = F.R.Scorer().to(device)
                train(model, root, out, meta, d, costs, rows, val, marker, arm, objective, warm)
                del model
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
