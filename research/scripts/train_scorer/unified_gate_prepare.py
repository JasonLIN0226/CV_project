"""Build a separate paired Gate holdout with the frozen training-time encoder.

Run once on a compute node with the project environment activated:
    python -m scripts.train_scorer.unified_gate_prepare
This never modifies the original bundle or fits a projection, model, or decoder.
"""
import argparse
import os
import PIL
from pathlib import Path

import numpy as np
import torch

from bounded_memory.data.io import file_hash, read_json, write_json, write_npz
from bounded_memory.encoders.ijepa import ENCODER_CONFIG
from bounded_memory.environments.gate.assets import load_episode_arrays, load_feature
from bounded_memory.environments.gate.structured_design import structured_pair_bundle
from bounded_memory.predictors.phase1.encoders import FrozenIJepa
from scripts.train_scorer.unified_gate import SPLITS, paths, reference_replay
from scripts.train_scorer import gate_patch_precision
from bounded_memory.encoders.ijepa import digest, EXPECTED_ENCODER_METADATA_SHA256


def render(config, split, index):
    scene, design, noisy = structured_pair_bundle(config, split, index, full_image_lines=True)
    _, _, clean = structured_pair_bundle(config, split, index, include_vertical_lines=False,
                                         full_image_lines=True)
    q = scene['query']
    cue = np.array([design.cue_start, design.cue_end], dtype=np.int64)
    rgb, actions, classes = [], [], []
    for label in (0, 1):
        obs = noisy[label]['episode']
        frames = noisy[label]['frames'][:q+1] + clean[label]['frames'][q+1:]
        rgb.append(np.stack([f.rgb for f in frames]))
        actions.append(obs['actions'])
        classes.append(obs['classes'])
        if not all(7 <= f.vertical_line_count <= 14 for f in frames[:q+1]):
            raise ValueError('Invalid nuisance count in observed prefix')
        if any(f.vertical_line_count for f in frames[q+1:]):
            raise ValueError('Nuisance lines in targets')
    np.testing.assert_array_equal(actions[0], actions[1])
    different = np.flatnonzero((rgb[0][:q+1] != rgb[1][:q+1]).any(axis=(1, 2, 3)))
    np.testing.assert_array_equal(different, np.arange(cue[0], cue[1]+1))
    if cue[1] > q-4 or not all(a != b for a, b in zip(classes[0][q+1:], classes[1][q+1:])):
        raise ValueError('Invalid paired cue or route')
    return np.stack(rgb), dict(scene=scene['seed'], cue=cue, actions=actions, classes=classes)


def check_encoder(root, config, records, encoder, scene_index=0, sibling=0):
    pair = [r for r in records if r['split'] == 'validation' and r['scene_index'] == scene_index]
    if len(pair) != 2:
        raise ValueError('Expected two validation siblings')
    row = pair[sibling]
    rgb, _ = render(config, 'validation', scene_index)
    source = load_episode_arrays(root, row, 'obs', ('rgb',))['rgb']
    np.testing.assert_array_equal(source, rgb[row['label']])
    z = load_feature(root, row, read_json(root/'features/index.json'))
    indices = [0, row['cue_start'], row['query'], row['query']+3, row['query']+6]
    ref = z[indices]
    # Match the original cache's episode-aligned pairs, including its final singleton.
    batch = int(config['encoder']['batch_size'])
    encoded = np.concatenate([encoder.encode(source[j:j+batch]) for j in range(0, len(source), batch)])
    err = encoded[indices]-ref
    relative = float(np.linalg.norm(err)/np.linalg.norm(ref))
    absolute = float(np.abs(err).max())
    all_relative = float(np.linalg.norm(encoded-z)/np.linalg.norm(z))
    all_absolute = float(np.abs(encoded-z).max())
    print('Gate encoder parity', scene_index, sibling, relative, absolute, all_relative, all_absolute, flush=True)
    if not np.isfinite(relative) or relative > 1e-4 or absolute > .01:
        raise ValueError('I-JEPA output differs from frozen validation features')
    if not np.isfinite(all_relative) or all_relative > 1e-4 or all_absolute > .01:
        raise ValueError('Full-episode features differ from frozen validation features')
    return dict(episode=row['id'], frames=indices, relative=relative, absolute=absolute,
                all_relative=all_relative, all_absolute=all_absolute)


def encode_split(config, split, history, encoder, batch_size, seen, indices=range(64)):
    rows = []
    for i in indices:
        rgb, meta = render(config, split, i)
        if meta['scene'] in seen or rgb.shape[1] != history+10:
            raise ValueError('Scene overlap or wrong history length')
        seen.add(meta['scene'])
        # Start a fresh sequence of batches for each sibling, as in phase1/cache.py.
        z = np.stack([np.concatenate([encoder.encode(frames[j:j+batch_size])
                                      for j in range(0, len(frames), batch_size)])
                      for frames in rgb])
        if z.shape != (*rgb.shape[:2], 5120) or not np.isfinite(z).all():
            raise ValueError('Invalid latent batch')
        q = history+3
        np.testing.assert_array_equal(z[0, q-3:q+1], z[1, q-3:q+1])
        rows.append(dict(**meta, z=z))
        if (i+1) % 16 == 0:
            print('Gate', split, i+1, 'pairs', flush=True)
    return {key:np.stack([row[key] for row in rows]) for key in rows[0]}


def main(batch_size, shard=None):
    root, work = paths()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Gate encoder on', device, flush=True)
    work.mkdir(parents=True, exist_ok=True)
    if not (work/'manifest.json').exists():
        config = read_json(root/'resolved_config.json')
        if config['data']['seed'] != 6301:
            raise ValueError('Unexpected Gate dataset')
        records = read_json(root/'dataset/manifest.json')['records']
        seen = {r['seed'] for r in records}
        cfg = dict(ENCODER_CONFIG, cache_dir=str(Path(os.environ['HF_HOME'])/'hub'))
        encoder = FrozenIJepa(cfg, device)
        if encoder.metadata['resolved_revision'] != cfg['revision']:
            raise ValueError('Unexpected I-JEPA revision')
        if batch_size != 2 or digest(encoder.metadata) != EXPECTED_ENCODER_METADATA_SHA256:
            raise ValueError('Mismatch with original feature cache metadata')
        if device.type == 'cuda':
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        gate_patch_precision.match_projection(encoder)
        probes = [(i, j) for i in (0, 17, 54, 95) for j in range(2)]
        checks = [check_encoder(root, config, records, encoder, i, j)
                  for i, j in (probes if shard is None else [probes[shard]])]
        info = dict(seed=6301, revision=cfg['revision'], pair_indices=list(range(64)),
                    config=file_hash(root/'resolved_config.json'), source=file_hash(__file__),
                    projection=file_hash(gate_patch_precision.__file__), device=str(device),
                    precision='TF32 patch operands for pairs, FP32 for final singleton',
                    torch=torch.__version__, pillow=PIL.__version__, metadata=digest(encoder.metadata),
                    check=checks[0], checks=checks, files={})
        if shard is not None:
            folder = work/'shards'
            folder.mkdir(exist_ok=True)
            history, split = list(SPLITS.items())[shard//4]
            start = (shard % 4)*16
            indices = list(range(start, start+16))
            path = folder/f'{shard}.npz'
            data = encode_split(config, split, history, encoder, batch_size, seen, indices)
            write_npz(path, **data)
            info.update(split=split, pair_indices=indices, files={split: file_hash(path)})
            write_json(path.with_suffix('.json'), info)
            return
        for history, split in SPLITS.items():
            data = encode_split(config, split, history, encoder, batch_size, seen)
            path = work/f'{split}.npz'
            write_npz(path, **data)
            info['files'][split] = file_hash(path)
            del data
        write_json(work/'manifest.json', info)
        del encoder
        torch.cuda.empty_cache()
    reference_replay(device)


def merge():
    root, work = paths()
    if (work/'manifest.json').exists():
        raise FileExistsError('Refusing to replace an existing Gate holdout')
    seen = {r['seed'] for r in read_json(root/'dataset/manifest.json')['records']}
    checks, files, sources = [], {}, {}
    for shard in range(8):
        history, split = list(SPLITS.items())[shard//4]
        start = (shard % 4)*16
        path = work/'shards'/f'{shard}.npz'
        info = read_json(path.with_suffix('.json'))
        if (info.pop('split') != split or info.pop('pair_indices') != list(range(start, start+16))
                or info.pop('files') != {split: file_hash(path)}):
            raise ValueError('Invalid Gate shard')
        check = info.pop('check')
        if info.pop('checks') != [check] or max(check['relative'], check['all_relative']) > 1e-4:
            raise ValueError('Invalid Gate validation parity')
        checks.append(check)
        if shard == 0:
            sources = info
        if (info != sources or info['config'] != file_hash(root/'resolved_config.json')
                or info['source'] != file_hash(__file__) or info['projection'] != file_hash(gate_patch_precision.__file__)
                or info['metadata'] != EXPECTED_ENCODER_METADATA_SHA256):
            raise ValueError('Mixed Gate encoding settings')
        if start == 0:
            parts = []
        with np.load(path, allow_pickle=False) as raw:
            if raw['z'].shape != (16, 2, history+10, 5120):
                raise ValueError('Unexpected shard shape')
            parts.append(dict(raw))
        for scene in parts[-1]['scene']:
            if int(scene) in seen:
                raise ValueError('Duplicate scene')
            seen.add(int(scene))
        if start == 48:
            dest = work/f'{split}.npz'
            write_npz(dest, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            files[split] = file_hash(dest)
    if len({c['episode'] for c in checks}) != 8:
        raise ValueError('Expected eight separate validation checks')
    write_json(work/'manifest.json', dict(**sources, files=files, check=checks[0],
                                         checks=checks, pair_indices=list(range(64))))
    reference_replay(torch.device('cpu'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--shard', type=int, choices=range(8))
    parser.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    if args.merge:
        merge()
    else:
        main(args.batch_size, args.shard)
