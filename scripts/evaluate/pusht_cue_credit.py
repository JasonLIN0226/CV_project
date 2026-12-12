"""Decompose the costs of each deletion in the first validation family at cue arrivals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer.pusht_exact_dp import geometry


@torch.inference_mode()
def audit(args):
    folder, data, d, _, _, archive = F.get_data(args)
    out = args.out / args.version / f'seed_{args.seed}'
    doc = json.loads((out / f'{args.group}_paths.json').read_text())
    examples = doc['examples']
    ids = [data['id'].tolist().index(eid) for eid in examples]
    rows = torch.tensor(ids, device=d['q'].device)
    q = int(data['q'][ids[0]])
    marker = doc['episodes'][examples[0]]['marker_frames']
    if not all(data['q'][i] == q and np.flatnonzero(data['marker'][i]).tolist() == marker for i in ids):
        raise ValueError('Mismatched sibling timing')
    costs = {t: torch.load(folder / 'costs' / f'{t}.pt', map_location='cpu', weights_only=True)[ids]
             .mean(-1).to(rows.device) for t in range(min(marker) + F.P.R, q + 1)}
    results = {eid: {} for eid in examples}
    for arm in ('terminal', 'dense'):
        name = args.group + '_' + arm
        actor = F.R.Scorer().to(rows.device).eval()
        checkpoint = folder / 'exact_all_clocks' / f'{name}.pt'
        actor.load_state_dict(torch.load(checkpoint, map_location=rows.device, weights_only=True))
        later = actor
        if args.group == 'one':
            later = F.R.Scorer().to(rows.device).eval()
            saved = torch.load(archive / 'scorers' / f'seed_{args.seed}.pt',
                               map_location=rows.device, weights_only=False)
            later.load_state_dict(saved.get('scorer', saved))
        pools, kept = F.trace(d, rows, actor)
        for b, eid in enumerate(examples):
            if kept[b].tolist() != doc['episodes'][eid]['kept'][name]:
                raise ValueError('Greedy path changed')
            results[eid][name] = {}
        future = 0.
        for t in sorted(costs, reverse=True):
            i, j, items, branch = geometry(t, rows.device)
            times = torch.full_like(rows, t)
            x = F.features(d, rows, times, items.expand(len(rows), -1))
            pi = F.all_logits(later, x, i, j).softmax(-1)
            weights = costs[t].new_tensor([float(t == q), float(t < q) / (q - F.FIRST)])
            post = future + costs[t][:, :, None] * weights
            future = (pi[..., None] * post[:, branch]).sum(2)
            if t - F.P.R not in marker:
                continue
            pool = pools[:, t - F.FIRST]
            p = actor(F.features(d, rows, times, pool)).softmax(1)
            for b, eid in enumerate(examples):
                actions = []
                for drop in range(3):
                    pair = [int(k) for a, k in enumerate(pool[b]) if a != drop]
                    col = F.pair_id(*pair)
                    final, early = post[b, col].tolist()
                    actions.append(dict(drop=int(pool[b, drop]), keep=pair, immediate=float(costs[t][b, col]),
                                        final=final, early_contribution=early, mixed=.5 * (early + final),
                                        probability=float(p[b, drop])))
                results[eid][name][str(t)] = dict(pool=pool[b].tolist(), greedy=kept[b,t-F.FIRST].tolist(),
                                                  actions=actions)
    result = dict(continuation='released' if args.group == 'one' else 'current', query=q,
                  cue_frames=marker, examples=results)
    path = out / f'{args.group}_cue_credit.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    print('Checked', name, len(results), 'episodes, query', q, 'cues', marker, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--group', choices=['dp', 'one'], default='dp')
    audit(parser.parse_args())
