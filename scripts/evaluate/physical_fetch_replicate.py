"""New development families for a fixed negative-control replication."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import numpy as np
from scripts.evaluate import physical_fetch_length as H

M,L = H.M,H.L


def family(seed):
    bank = M.family(seed)
    long = H.family((seed,bank['cal_state'],bank['cal_history'],bank['profiles']))
    return bank,long


def main():
    paths = [L.WORK/f'replicate_{name}.npz' for name in ('collision','length')]
    out = L.OUT/'replicate_banks.json'
    if any(p.exists() for p in paths) or out.exists():
        raise FileExistsError(out)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as jobs:
        for j,v in enumerate(jobs.map(family,range(26100,26148))):
            rows.append(v)
            if (j+1)%4==0:
                print(j+1,round(perf_counter()-start,2),flush=True)
    banks = [L.stack(group) for group in zip(*rows)]
    for bank, path in zip(banks, paths):
        assert all(np.isfinite(v).all() for v in bank.values())
        with path.open('xb') as f:
            np.savez_compressed(f,**bank)
    b,t = banks
    np.testing.assert_array_equal(b['seed'],t['seed'])
    contacts = b['contacts']
    info = dict(seeds=[26100,26147], seconds=perf_counter()-start,
                sources=[L.sha(p) for p in (__file__,M.__file__,H.__file__,L.__file__,L.OUT/'replicate.md')],
                banks=[L.sha(p) for p in paths], long_probes=t['violation'].size,
                calibration=48*48, joint=b['violation'].size, repeats=48*(9+6),
                near=int(contacts[...,2].sum()),far=int(contacts[...,1].sum()),
                collisions=int(contacts[...,0].sum()), success_without_contact=int(b['success'][~contacts[...,0]].sum()),
                joint_violations=int(b['violation'].sum()),probe_violations=int(t['violation'].sum()))
    with out.open('x') as f:
        json.dump(info,f,indent=2)


if __name__=='__main__':
    main()
