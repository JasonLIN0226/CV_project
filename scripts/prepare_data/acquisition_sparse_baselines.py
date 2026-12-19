"""Put hash-verified archived selector weights in the synced analysis cache."""
import hashlib
import json
import os
from pathlib import Path

from scripts.prepare_data.acquisition_sparse_stage import ROOT, RUNS, STUDY, VERS, put


def main():
    work = Path(os.environ['BM_SCRATCH'])/'reproduction'
    study = 'acquisition_learned_20261213'
    for stem in ('pafu','targets'):
        for v in VERS:
            for s in (17,29,43):
                src = work/study/v/f'reader_{s}'/stem
                dest = ROOT/'build'/STUDY/'weights'/v/str(s)
                info = json.loads((RUNS/study/v/f'{stem}_{s}.json').read_text())['fit']
                for name,meta in info['arms'].items():
                    raw=(src/(name+'.pt')).read_bytes()
                    assert hashlib.sha256(raw).hexdigest()==meta['sha256']
                    put(dest/(name+'.pt'),raw)
                print(stem,v,s,len(info['arms']),flush=True)


if __name__=='__main__':
    main()
