"""Check the original cached features and encoder metadata on five reference frames."""
import os
from pathlib import Path
import numpy as np
import torch
import PIL
from bounded_memory.encoders.ijepa import ENCODER_CONFIG, digest
from scripts.train_scorer.unified_gate_prepare import (paths, read_json, load_episode_arrays,
    load_feature, FrozenIJepa, render)


def main():
    root, _ = paths()
    records = read_json(root/'dataset/manifest.json')['records']
    row = next(r for r in records if r['split'] == 'validation' and r['scene_index'] == 0)
    rgb, _ = render(read_json(root/'resolved_config.json'), 'validation', 0)
    source = load_episode_arrays(root, row, 'obs', ('rgb',))['rgb']
    np.testing.assert_array_equal(source, rgb[row['label']])
    ix = read_json(root/'features/index.json')
    z = load_feature(root, row, ix)
    indices = [0, row['cue_start'], row['query'], row['query']+3, row['query']+6]
    cfg = dict(ENCODER_CONFIG, cache_dir=str(Path(os.environ['HF_HOME'])/'hub'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = FrozenIJepa(cfg, device)
    print('versions', PIL.__version__, torch.__version__, device)
    print('metadata', digest(enc.metadata), ix['encoder_hash'])
    print('different fields', [k for k,v in ix['encoder'].items() if digest(v) != digest(enc.metadata[k])])
    print('attention', enc.model.config._attn_implementation)
    if os.getenv("GATE_PATCH_CHECK") in ("1", "validate"):
        from scripts.train_scorer.gate_patch_precision import match_projection
        match_projection(enc)
        if os.environ["GATE_PATCH_CHECK"] == "validate":
            from scripts.train_scorer.unified_gate_prepare import check_encoder
            config = read_json(root/'resolved_config.json')
            for index in (0, 17, 54, 95):
                for sibling in (0, 1):
                    check_encoder(root, config, records, enc, index, sibling)
            return
        feat = np.concatenate([enc.encode(source[j:j+2]) for j in range(0, len(source), 2)])
        diff = feat - z
        print("Projection check", np.linalg.norm(diff,axis=1) / np.linalg.norm(z,axis=1))
        print("Reference five", np.linalg.norm(diff[indices])/np.linalg.norm(z[indices]),
              np.abs(diff[indices]).max())
        return
    for attn in ('eager', 'sdpa'):
        enc.model.set_attn_implementation(attn)
        feat = np.concatenate([enc.encode(source[j:j+2]) for j in range(0, len(source), 2)])
        err = feat-z
        print(attn, 'relative by frame', np.linalg.norm(err,axis=-1)/np.linalg.norm(z,axis=-1))
        print(attn, 'original five', np.linalg.norm(err[indices])/np.linalg.norm(z[indices]), np.max(np.abs(err[indices])))


if __name__ == '__main__':
    main()
