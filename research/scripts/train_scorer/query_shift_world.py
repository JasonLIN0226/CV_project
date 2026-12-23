"""Train the recent-only PushT model, freeze it and train the history residual."""
import fcntl
import os
import sys
from pathlib import Path
import torch
from scripts.train_scorer import query_shift_common as C

A = C.A


def schedule(q, seed, condition):
    """An epoch is one forecast per training episode, including every clock over 60 epochs."""
    if condition == "replica":
        return q[None].expand(A.EPOCHS,-1), torch.ones(A.EPOCHS,len(q),device=q.device)
    rng = torch.Generator().manual_seed(seed + 957)
    n = q.cpu() - A.F.FIRST
    if n.min() < 1 or n.max() >= A.EPOCHS:
        raise ValueError('Cannot cover the trajectory in the fixed training budget')
    k = torch.rand(A.EPOCHS, len(n), generator=rng).argsort(0)
    t = k.minimum(n) + A.F.FIRST
    if condition == 'uniform':
        w = (A.EPOCHS / (n + 1.0)) * torch.where(k < n, 1., 1./(A.EPOCHS-n))
    else:
        w = .5 * A.EPOCHS / torch.where(k < n, n, A.EPOCHS-n)
    torch.testing.assert_close(w.sum(0), torch.full_like(n, A.EPOCHS, dtype=w.dtype))
    return t.to(q.device), w.to(q.device)


def fit(d, y, b, seed, condition, mode, base=None):
    device = d['q'].device
    start = A.timer(device)
    torch.manual_seed(seed + (0 if base is None else 200))
    net = A.Reader(adapter=base is not None).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.EPOCHS)
    times, weights = schedule(d['q'], seed, condition)
    torch.manual_seed(seed+500)
    n = len(d['q'])
    hist = []
    for epoch in range(A.EPOCHS):
        gen = torch.Generator().manual_seed(seed + 103 * epoch)
        t = times[epoch]
        ctx = A.context(d, torch.arange(n, device=device), t)
        if base is not None:
            fixed = base(ctx)
            idx, mask = A.slot_indices(t, mode)
            if mode == 'full' and condition == 'exposure':
                keep = torch.rand(n, device=device) < .5
                rank = torch.rand(mask.shape, device=device).masked_fill(~mask, 2.)
                two = rank.topk(2, largest=False).indices.sort(1).values
                idx[keep, :2] = two[keep]
                mask[keep, 2:] = False
        total = torch.zeros((), device=device)
        for i, r in enumerate(torch.randperm(n, generator=gen).to(device).split(A.BATCH)):
            if base is None:
                pred = net(ctx[r])
            else:
                mem = A.slots(d, r, t[r], idx[r], mask[r])
                delta = net(ctx[r], mem, mask[r])
                if epoch == i == 0 and delta.abs().max().item() != 0:
                    raise ValueError('Initial adapter must leave forecasts unchanged')
                pred = fixed[r] + delta
            loss = A.mse(pred, y['y'][r,t[r]], y['squared'][r,t[r]], b).mean(-1)
            objective = (loss * weights[epoch,r]).mean()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
            total += objective.detach() * len(r)
        decay.step()
        hist.append(total.item()/n)
    net.eval().requires_grad_(False)
    info = dict(seconds=A.timer(device)-start, mse=hist, predictions=n*A.EPOCHS,
                updates=A.EPOCHS*((n+A.BATCH-1)//A.BATCH), trainable=A.count(net),
                distinct_queries=(n if condition=='replica' else int((d['q']-A.F.FIRST+1).sum())),
                frozen_base_predictions=0 if base is None else n*A.EPOCHS,
                final_weight=float(weights.masked_fill(times!=d['q'], 0.).mean()))
    print(mode, info['seconds'], info['mse'][-1], flush=True)
    return net, info


def run(args):
    sys.addaudithook(C.X.P.P.block_private)
    folder, out = C.paths(args)
    folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    version, seed = C.TASKS[args.task]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(version, seed, args.condition, device, flush=True)
    file = folder/'reader.pt'
    if (out/'world.json').is_file():
        C.weights(args, 'cpu')
        return
    d, y, b = C.inputs(args, 'train', device)
    rows = torch.arange(len(d['q']), device=device)
    for field in ('y', 'squared'):
        torch.testing.assert_close(y[field][rows,d['q']], d[field], atol=2e-4, rtol=1e-5)
    info = dict(version=version, seed=seed, condition=args.condition, job=os.getenv('SLURM_JOB_ID'),
                device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                torch=str(torch.__version__), code=A.sha(Path(__file__)), predictions_per_epoch=len(rows))
    if args.condition == 'final':
        source = args.work/C.X.T.SOURCE/version/f'reader_{seed}'
        ref = C.read(C.archive_root(args)/C.X.W.TRANSFER/version/f'transfer_{seed}.json')['fit']['origin']['reader.pt']
        if A.sha(source/'reader.pt') != ref:
            raise ValueError('Original checkpoint changed')
        info['origin'] = ref
        weights = A.load(source/'reader.pt','cpu')
    else:
        base, info['recent'] = fit(d, y, b, seed, args.condition, 'recent')
        weights = {'recent': base.state_dict()}
        for mode in ['full', 'empty']:
            net, info[mode] = fit(d, y, b, seed, args.condition, mode, base)
            weights[mode] = net.state_dict()
    A.F.atomic_save(weights, file)
    info['sha256'] = A.sha(file)
    C.write_json(out/'world.json', info)
    print('Frozen', file, info['sha256'])


if __name__ == '__main__':
    args = C.parser().parse_args()
    folder = C.paths(args)[0]
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'world.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)
