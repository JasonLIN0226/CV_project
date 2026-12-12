"""Export greedy retained pairs and the first PushT validation episode for playback."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F


def example_frames(root, eid, episode):
    index = json.loads((root / 'observation_index.json').read_text())
    record = next(e for e in index['records'] if e['split'] == 'validation' and e['id'] == eid)
    if record['id'] != eid or record['query_frame'] != episode['q']:
        raise ValueError('First validation episode disagrees with the packed inputs')
    source = root / record['observations']
    if hashlib.sha256(source.read_bytes()).hexdigest() != record['observations_sha256']:
        raise ValueError('RGB archive checksum mismatch')
    length = episode['q'] + max(F.P.HORIZONS) + 1
    with np.load(source, allow_pickle=False) as archive:
        rgb = archive['rgb'][:length]
        if not np.array_equal(archive['timestamps'][:length], np.arange(length)):
            raise ValueError('Missing or misaligned observation timestamps')
    if rgb.dtype != np.uint8 or rgb.shape != (length, 96, 96, 3):
        raise ValueError(f'Unexpected RGB shape or dtype {rgb.shape} {rgb.dtype}')
    meta = json.loads((root / 'evaluation_only' / f'{eid}.json').read_text())
    px = meta['marker_px'][:length]
    if len(px) != length or [t for t, xy in enumerate(px) if xy is not None] != episode['marker_frames']:
        raise ValueError('Marker locations disagree with the packed marker frames')
    for t in episode['marker_frames']:
        x, y = map(round, px[t])
        if not np.array_equal(rgb[t, y, x], [220, 20, 20]):
            raise ValueError(f'Cue pixel not found at the annotated position on frame {t}')
    episode.update(marker_px=px, test_start_frame=record['test_start_frame'],
                   rgb_shape=list(rgb.shape), observations_sha256=record['observations_sha256'])
    return rgb


@torch.inference_mode()
def export(args):
    directory = args.work / args.version / f'seed_{args.seed}'
    out = args.out / args.version / f'seed_{args.seed}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with np.load(directory / 'pack.npz', allow_pickle=False) as pack:
        val = np.flatnonzero(pack['split'] == 'validation')
        ids = pack['id'][val].tolist()
        markers = pack['marker'][val]
        d = {key: torch.as_tensor(pack[key][val], device=device) for key in ('p', 'actions', 'q')}
    if len(ids) != 96 or len(set(ids)) != len(ids):
        raise ValueError('Expected 96 distinct validation episodes')
    clocks = d['q'].tolist()
    episodes = {eid: dict(q=q, marker_frames=np.flatnonzero(marker).tolist(), kept={})
                for eid, q, marker in zip(ids, clocks, markers)}
    reference = out / f'{args.group}.json'
    report = json.loads(reference.read_text()) if reference.is_file() else None
    if report is not None and (report['ids'] != ids or report['clocks'] != clocks
                               or report['version'] != args.version or report['seed'] != args.seed):
        raise ValueError('Inconsistent evaluation episode order, clocks or configuration')
    rows = torch.arange(len(ids), device=device)
    for arm in ('terminal', 'dense'):
        name = f'{args.group}_{arm}'
        checkpoint = directory / 'exact_all_clocks' / f'{name}.pt'
        model = F.R.Scorer().to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        _, path = F.trace(d, rows, model)
        path = path.cpu().numpy()
        for i, (eid, q) in enumerate(zip(ids, clocks)):
            kept = path[i, :q - F.FIRST + 1].tolist()
            if report is not None and kept[-1] != report['methods'][name]['kept'][i]:
                raise ValueError(f'Final retained pair changed for {name}, {eid}')
            episodes[eid]['kept'][name] = kept
    example = ids[0]
    root = args.data_root / F.VERSIONS[args.version]['corpus']
    family = [eid for eid in ids if eid.rsplit('_', 1)[0] == example.rsplit('_', 1)[0]]
    if len(family) != 3:
        raise ValueError('Expected three sibling observations')
    examples = {eid: example_frames(root, eid, episodes[eid]) for eid in family}
    result = dict(version=args.version, seed=args.seed, group=args.group, ids=ids,
                  validation_episodes=len(ids), first_clock=F.FIRST, recent_frames=F.P.R,
                  checked_against_evaluation=report is not None, example_id=example, examples=family, episodes=episodes)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'.{args.group}.{os.getpid()}.tmp'
    with tmp.open('wb') as file:
        np.savez_compressed(file, **examples)
    tmp.replace(out / 'example_rgb.npz')
    tmp.write_text(json.dumps(result, allow_nan=False) + '\n')
    tmp.replace(out / f'{args.group}_paths.json')
    print(args.version, args.seed, args.group, len(ids), 'episodes, checked', report is not None,
          'examples', family, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', choices=('v5b', 'v5c'), required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--group', choices=('one', 'dp'), default='dp')
    export(parser.parse_args())


if __name__ == '__main__':
    main()
