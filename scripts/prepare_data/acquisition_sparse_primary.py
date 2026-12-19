"""Stage the completed primary and cold 16-path arms independently of the optional 4-path grid."""
import hashlib
import json
import os
from pathlib import Path

from scripts.prepare_data.acquisition_sparse_stage import ROOT, RUNS, STUDY, VERS, put


def main():
    root=Path(os.environ['BM_SCRATCH'])/'reproduction'/STUDY
    for v in VERS:
        for seed in (17,29,43):
            for arm in ('cold16','mixed16'):
                meta=json.loads((RUNS/STUDY/v/f'{arm}_{seed}.json').read_text())['fit']
                data=(root/v/f'reader_{seed}'/arm/'final.pt').read_bytes()
                assert hashlib.sha256(data).hexdigest()==meta['checkpoint']
                put(ROOT/'build'/STUDY/'weights'/v/str(seed)/f'{arm}.pt',data)
                print(v,seed,arm,'verified')


if __name__=='__main__':
    main()
