"""Prepare frozen PushT reader inputs and exact low-rank MSE targets for every forecast origin."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bounded_memory.environments.pusht import train_pusht_cog_predictor as P
from bounded_memory.environments.pusht.corpora import VERSIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--version', choices=('v5b', 'v5c'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    corpus = VERSIONS[args.version]['corpus']
    root = args.data_root / corpus
    features = args.data_root / (corpus + '-ijepa')
    path = features / 'predictors' / f'seed_{args.seed}.pt'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = Path(__file__).resolve().parents[2] / 'runs/pusht_baselines_20261204' / args.version / f'seed_{args.seed}' / 'controls.json'
    assert json.loads(reference.read_text())['predictor_sha256'] == digest
    ck = torch.load(path, map_location='cpu', weights_only=False)
    bases = ck['bases']
    records = [e for e in json.loads((root/'observation_index.json').read_text())['records'] if e['split'] in P.SPLITS]
    n, tmax = len(records), max(e['query_frame'] for e in records) + 1
    p = np.zeros((n, tmax, P.RANK), np.float32)
    act = np.zeros((n,tmax + max(P.HORIZONS),2), np.float32)
    y = np.zeros((n,tmax,len(P.HORIZONS),P.RANK), np.float32)
    squared = np.zeros(y.shape[:-1], np.float32)
    marker = np.zeros((n,tmax), bool)
    cog, current, recent_val, future_val = [], [], [], []
    gram = bases['out_basis'].T @ bases['out_basis']
    if np.max(np.abs(gram-np.eye(P.RANK))) > 5e-5:
        raise ValueError('checkpoint output basis is not orthonormal')
    for i,e in enumerate(records):
        eid, q = e['id'], e['query_frame']
        with np.load(root/e['observations'], allow_pickle=False) as f:
            a = f['actions_normalized'].astype(np.float32)
        needed = q + max(P.HORIZONS)
        if len(a) < needed: raise ValueError(f'Missing future actions for {eid}')
        act[i,:needed] = a[:needed]
        meta = json.loads((root/'evaluation_only'/f'{eid}.json').read_text())
        marker[i,meta['marker_frames']] = True
        cog.append(meta['cog_class'])
        z = (np.load(features/'features'/f'{eid}.npy').astype(np.float32)-bases['mean'])/bases['std']
        p[i,:q+1] = (z[:q+1]-bases['proj_mean']) @ bases['proj']
        for hi,h in enumerate(P.HORIZONS):
            diff = z[h:q+h+1] - z[:q+1] - bases['target_mean'][hi]
            y[i,:q+1,hi] = diff @ bases['out_basis']
            squared[i,:q+1,hi] = np.einsum('ij,ij->i',diff,diff)
        if e['split']=='validation':
            current.append(z[q]); recent_val.append(z[q-P.R+1:q+1]); future_val.append(z[q+np.array(P.HORIZONS)])
        if i % 600 == 0: print(f'projected {i}/{n}', flush=True)
    dest = args.work/args.version/f'seed_{args.seed}'
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'pack.tmp').open('wb') as f:
        np.savez(f, p=p, actions=act, y=y, squared=squared, gram=gram, marker=marker,
                 id=[e['id'] for e in records], family=[e['family_id'] for e in records], cog=cog,
                 q=[e['query_frame'] for e in records], split=[e['split'] for e in records],
                 dim=len(bases['mean']), predictor_sha256=digest, val_current=current, val_recent=recent_val,
                 val_future=future_val)
    (dest/'pack.tmp').replace(dest/'pack.npz')
    print(f'{corpus} {args.seed}, queries {min(e["query_frame"] for e in records)} to {tmax-1}, {n} episodes', flush=True)


if __name__ == '__main__':
    main()
