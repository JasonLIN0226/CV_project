"""Encode previously unseen hold images with the original checkpoint, after a compatibility check."""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory.environments.pusht.corpora import VERSIONS
from bounded_memory.environments.pusht.probe_pusht_cog_features import ENCODER
from bounded_memory.predictors.phase1.encoders import FrozenIJepa
from scripts.prepare_data.acquisition_sparse_stage import ROOT, RUNS, STUDY, VERS, put


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    work = Path(os.environ['BM_SCRATCH'])/'pusht'
    cache = ROOT/'build'/STUDY
    out = RUNS/STUDY
    cfg = {**ENCODER,'cache_dir':str(Path(os.environ['HF_HOME'])/'hub'),'batch_size':8}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FrozenIJepa(cfg,device)
    assert not net.model.training and not any(p.requires_grad for p in net.model.parameters())
    assert net.metadata['resolved_revision']==cfg['revision']
    report = dict(revision=cfg['revision'],device=str(device),torch=str(torch.__version__),script=sha(Path(__file__)))
    for v in VERS:
        corpus = VERSIONS[v]['corpus']
        data = work/corpus
        ref = work/(corpus+'-ijepa')/'features'
        dev = json.loads((out/'native_hashes.json').read_text())[v]
        imgs, targets = [], []
        for i in (0,54,81,93):
            episode = dev[i]['id']
            with np.load(data/'observations'/(episode+'.npz'),allow_pickle=False) as native:
                rgb=native['rgb']
            assert hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()==dev[i]['rgb']
            imgs.extend(rgb[[42,44]])
            targets.extend(np.load(ref/(episode+'.npy'),allow_pickle=False)[[42,44]])
        pred = net.encode(np.stack(imgs))
        absolute=float(np.abs(pred-targets).max())
        relative=float(np.linalg.norm(pred-targets)/np.linalg.norm(targets))
        print(v,'original comparison',absolute,relative,flush=True)
        if relative>1e-4 or absolute>.01:
            raise ValueError('Frozen I-JEPA compatibility check failed')
        path=cache/f'hold_new_{v}.npy'
        raw=np.load(path,allow_pickle=False)
        assert raw.shape[1:]==(96,96,3) and raw.dtype==np.uint8
        z=np.concatenate([net.encode(raw[j:j+8]) for j in range(0,len(raw),8)])
        assert z.shape==(len(raw),5120) and np.isfinite(z).all()
        buf=io.BytesIO()
        np.save(buf,z,allow_pickle=False)
        dest=cache/f'hold_z_{v}.npy'
        put(dest,buf.getvalue())
        report[v]=dict(absolute=absolute,relative=relative,reference_frames=len(pred),images=len(raw),
                       input_sha256=sha(path),output_sha256=sha(dest))
    put(out/'hold_encode.json',(json.dumps(report,indent=2)+'\n').encode())


if __name__=='__main__':
    main()
