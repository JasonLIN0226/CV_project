"""Check dense history, matched missing/mismatched memory and policy transfer."""
import copy
import sys
from time import monotonic

import torch

from scripts.train_scorer import query_shift_common as C
from scripts.evaluate import acquisition_clock_controls as K

A, X = C.A, C.X
FIRST = A.F.FIRST


def collapse(q, grid):
    out = {k: v.tolist() for k, v in K.collapse(grid,q).items()}
    for i, h in enumerate(A.HORIZONS):
        for k, v in K.collapse(grid[:,:, i:i+1].expand(-1,-1,2),q).items():
            if k != 'mixed':
                out[f'{k}_{h}'] = v.tolist()
    return out


@torch.inference_mode()
def controls(args, d, y, b, base, adapter, donor, meta):
    q = d['q']
    empty = C.frozen(C.weights(args,q.device), 'empty', q.device)
    values = {}
    pairs = 0
    for t in range(FIRST, int(q.max())+1):
        r = torch.where(q >= t)[0]
        ts = torch.full_like(r,t)
        part = dict(p=d['p'][r], actions=d['actions'][r], q=ts,
                    y=y['y'][r,t], squared=y['squared'][r,t])
        scores, _, n, _ = K.clock(part, b, base, empty, adapter)
        pairs += n
        idx, valid = A.slot_indices(ts, 'full')
        ctx = A.context(d,r,ts)
        shuffled = base(ctx) + adapter(ctx, A.slots(d,donor[r],ts,idx,valid),valid)
        scores['full_swap'] = A.mse(shuffled, part['y'], part['squared'], b)
        for key, x in scores.items():
            if key not in values:
                values[key] = torch.zeros(len(q), int(q.max())-FIRST+1, 2, dtype=torch.float64)
            values[key][r,t-FIRST] = x.double()
    meta['legal_pairs'] = pairs
    rows = {key: collapse(q, grid) for key,grid in values.items()}
    if args.condition == 'final':
        version, seed = C.TASKS[args.task]
        archive = C.archive_root(args)/'acquisition_clock_controls_20261213'/version/f'controls_{seed}.json'
        if archive.is_file():
            old = C.read(archive)
            for key in K.ARMS:
                for metric in ('early','terminal'):
                    torch.testing.assert_close(torch.tensor(rows[key][metric]),
                        torch.tensor(old['scores'][key][metric]),atol=6e-5,rtol=0)
            meta['archived_replay'] = A.sha(archive)
    # This historical fit predates this audit. Holding it fixed lets us test
    # the effect of the world model without waiting on or tuning a new selector.
    version, seed = C.TASKS[args.task]
    receipt = C.read(C.archive_root(args)/C.CLOCKS/version/f'crossover_{seed}.json')
    fp = args.work/C.CLOCKS/version/f'reader_{seed}'/'terminal_mixed_DP.pt'
    if A.sha(fp) != receipt['fit']['arms']['terminal_mixed_DP']['sha256']:
        raise ValueError('Unrecognized archived selector')
    net = A.F.R.Scorer()
    net.load_state_dict(A.load(fp,'cpu'))
    pools, last = X.W.rollout(d,torch.arange(len(q)),net.eval().requires_grad_(False))
    r,ix = torch.where(torch.arange(FIRST,int(q.max())+1)[None,:] <= q[:,None])
    t = FIRST+ix
    pair = torch.cat((pools[:,1:,:2],last[:,None]),1)[r,ix]
    valid = torch.ones_like(pair,dtype=torch.bool)
    ctx = A.context(d,r,t)
    for label, src in [('archived_DP',r),('archived_swap',donor[r])]:
        pred = base(ctx)+adapter(ctx,A.slots(d,src,t,pair,valid),valid)
        grid = torch.zeros(len(q),int(q.max())-FIRST+1,2)
        grid[r,ix] = A.mse(pred,y['y'][r,t],y['squared'][r,t],b)
        rows[label] = collapse(q,grid)
    meta['archived_selector'] = A.sha(fp)
    if args.condition == 'final':
        for m in ('early','terminal'):
            meta[m+'_original_max_error'] = float((torch.tensor(rows['archived_DP'][m])-
                torch.tensor(receipt['scores']['terminal_mixed_DP'][m])).abs().max())
    return rows


@torch.inference_mode()
def transfer(args, d, y, b, base, adapter, donor, meta):
    q = d['q']
    rows = torch.arange(len(q))
    r, ix = torch.where(torch.arange(FIRST, int(q.max())+1)[None,:] <= q[:,None])
    t = ix + FIRST
    ctx = A.context(d,r,t)
    recent = base(ctx)
    out = {}
    for key in sorted({'final','balanced',args.condition}):
        orig = copy.copy(args)
        orig.condition = key
        folder, report = C.paths(orig)
        arm = 'terminal_mixed_DP'
        entry = C.read(report/'learned_terminal.json')
        fp = folder/'learned_terminal'/entry['meta'].get('device_folder','')/(arm+'.pt')
        if A.sha(fp) != entry['meta']['fit']['arms'][arm]['sha256']:
            raise ValueError('Selector identity')
        net = A.F.R.Scorer()
        net.load_state_dict(A.load(fp,'cpu'))
        pools, last = X.W.rollout(d, rows, net.eval().requires_grad_(False))
        kept = torch.cat([pools[:,1:,:2], last[:,None]],1)[r,ix]
        if not ((kept[:,0] >= 0) & (kept[:,0]<kept[:,1]) & (kept[:,1]<=t-A.R)).all():
            raise ValueError('Illegal rollout')
        valid = torch.ones_like(kept,dtype=torch.bool)
        for label, src in [('DP',r),('swap',donor[r])]:
            pred = recent + adapter(ctx,A.slots(d,src,t,kept,valid),valid)
            loss = A.mse(pred,y['y'][r,t],y['squared'][r,t],b)
            grid = torch.zeros(len(q),int(q.max())-FIRST+1,2)
            grid[r,ix] = loss
            record = collapse(q,grid)
            if key == args.condition and label == 'DP':
                for m in ('early','terminal'):
                    # CPU/GPU near-ties are recorded separately.
                    meta[m+'_max_replay_error'] = float((torch.tensor(record[m])-
                        torch.tensor(entry['methods'][arm][m])).abs().max())
            out[f'{key}_fixed_{label}'] = record
    return out


def run(args):
    sys.addaudithook(A.block_private)
    started = monotonic()
    version, seed = C.TASKS[args.task]
    d, y, b, base, adapter, _, _ = C.load(args,'validation',torch.device('cpu'))
    groups = C.read(args.work/X.T.SOURCE/version/'groups.json')
    q = d['q']
    donor = A.donors(groups,q)
    if not (q[donor]>=q).all():
        raise ValueError('Invalid donor')
    meta = dict(groups=groups,q=q.tolist(),donors=donor.tolist(),queries=int((q-FIRST+1).sum()))
    name, method = ('cross',transfer) if args.cross else ('controls',controls)
    methods = method(args,d,y,b,base,adapter,donor,meta)
    meta['seconds'] = monotonic()-started
    C.save(args,name,methods,meta)


if __name__ == '__main__':
    p = C.parser()
    p.add_argument('--cross',action='store_true')
    run(p.parse_args())
