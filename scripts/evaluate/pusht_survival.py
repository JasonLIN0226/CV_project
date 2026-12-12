"""Exact training-set cue survival and a diagnostic intervention protecting the final cue."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer.pusht_exact_dp import geometry, tables


@torch.inference_mode()
def survival(model, d, costs, rows, marker):
    device = rows.device
    q = d['q'][rows]
    k = (marker * torch.arange(marker.shape[1], device=device)).amax(1)
    if (marker[:, :2].any() or (k < 2).any() or (k + F.P.R >= q).any()):
        raise ValueError('Invalid arrival or control pair')
    n = len(rows)
    # First three columns follow the selector. The next three protect the last cue.
    comparisons = torch.full((n, 3, 6), torch.nan, device=device)
    future = 0.
    for t in sorted(costs, reverse=True):
        i, j, items, branch = geometry(t, device)
        a = t - F.P.R
        ii, jj = F.pairs(a+1, device)
        terminal = (q == t)[:, None]
        price = costs[t][rows]
        immediate = torch.stack((price * terminal, price * ((q > t) / (q - F.FIRST))[:, None],
                                 terminal & (marker[:, ii] | marker[:, jj])), -1)
        post = immediate.repeat(1, 1, 2) + future
        at = torch.where(k == a)[0]
        comparisons[at] = post[at][:, branch[0]]
        future = torch.empty((n, len(i), 6), device=device)
        batch = max(1, min(128, 8192 // len(i)))
        for ix in torch.arange(n, device=device).split(batch):
            ids = rows[ix]
            x = F.features(d, ids, torch.full_like(ids, t), items.expand(len(ids), -1))
            logits = F.all_logits(model, x, i, j)
            allowed = (ii[branch] == k[ix, None, None]) | (jj[branch] == k[ix, None, None])
            mask = ~allowed & allowed.any(-1, keepdim=True)
            protect = logits.masked_fill(mask, -torch.inf).softmax(-1)
            children = post[ix][:, branch]
            future[ix, :, :3] = (logits.softmax(-1)[..., None] * children[..., :3]).sum(2)
            future[ix, :, 3:] = (protect[..., None] * children[..., 3:]).sum(2)
    if not torch.isfinite(comparisons).all():
        raise ValueError('Missed a final cue arrival')
    np.testing.assert_allclose(comparisons[:, :2, 5].cpu(), 1, atol=2e-5)
    np.testing.assert_allclose(comparisons[:, 2, 2].cpu(), 0, atol=2e-5)
    np.testing.assert_allclose(comparisons[:, 2, 0:3].cpu(), comparisons[:, 2, 3:6].cpu(), atol=2e-5)
    return future[:, 0, :3].cpu().numpy(), comparisons.cpu().numpy()


def summarize(initial, comparisons):
    dropped = comparisons[:, 2, :3]
    result = dict(n=len(dropped), initial_cue_probability=float(initial[:, 2].mean()),
                  drop_final=float(dropped[:, 0].mean()), drop_early=float(dropped[:, 1].mean()))
    for name, offset in [('normal', 0), ('protected', 3)]:
        kept = comparisons[:, :2, offset:offset+3].mean(1)
        final_gain = dropped[:, 0] - kept[:, 0]
        early_cost = kept[:, 1] - dropped[:, 1]
        result[name] = dict(probability=float(kept[:, 2].mean()), final_gain=float(final_gain.mean()),
                            early_cost=float(early_cost.mean()), mixed_gain=float(((final_gain-early_cost)/2).mean()),
                            better_final=int((final_gain > 1e-6).sum()),
                            better_mixed=int((final_gain > early_cost+1e-6).sum()),
                            reversal=int(((final_gain > 1e-6) & (early_cost > final_gain+1e-6)).sum()))
    return result


def main(args):
    directory, data, d, _, _, archive = F.get_data(args)
    device = d['q'].device
    costs = tables(directory, data, device)
    train = np.flatnonzero(data['split'] == 'train')
    examples = np.flatnonzero(data['split'] == 'validation')[:3]
    ids = np.r_[train, examples]
    rows = torch.as_tensor(ids, device=device)
    marker = torch.as_tensor(data['marker'][ids], device=device)
    models = ['released'] if args.group == 'one' else ['dp_terminal', 'dp_dense']
    out = args.out / args.version / f'seed_{args.seed}'
    results = {}
    for name in models:
        path = (archive / 'scorers' / f'seed_{args.seed}.pt' if name == 'released'
                else directory / 'exact_all_clocks' / f'{name}.pt')
        model = F.R.Scorer().to(device).eval()
        saved = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(saved.get('scorer', saved))
        initial, comparisons = survival(model, d, costs, rows, marker)
        result = dict(train=summarize(initial[:len(train)], comparisons[:len(train)]),
                      examples={data['id'][row]: summarize(initial[j:j+1], comparisons[j:j+1])
                                for j, row in enumerate(examples, start=len(train))})
        print(args.version, name, result['train'], flush=True)
        results[name] = result
    path = out / f'{args.group}_survival.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--group', choices=['dp', 'one'], default='dp')
    main(parser.parse_args())
