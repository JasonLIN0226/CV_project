"""Recompute the two paired analyses using the archived commands. Requires NumPy only."""
import hashlib
import json
from pathlib import Path
import numpy as np

G = Path(__file__).resolve().parent
F = G.with_name('fetch_learned_20261219')


def read(folder, name):
    return json.loads((folder / name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder):
    results, lock = read(folder,'results.json'), read(folder,'lock.json')
    assert results['lock']==digest(folder/'lock.json')
    assert results['actions']==digest(folder/'actions.npz')
    assert read(folder,'physical_receipt.json')['protocol']==digest(folder/'protocol.md')
    if folder==G:
        assert lock['parent']==digest(F/'lock.json')
        assert read(folder,'physical_receipt.json')['seeds']==list(range(82800,82864))
        champion=min(read(F,'lock.json')['dev_and_training'].items(),key=lambda p:(-p[1]['dev'],p[0]))[0]
        assert champion==lock['rival']
    else:
        assert read(folder,'physical_receipt.json')['seeds']==list(range(82100,82164))
    per_setup = {}
    with np.load(folder/'actions.npz') as a:
        x,y = a['x'],a['y']
        assert x.shape==(8192,16) and y.shape==(8192,64) and np.isin(y,[0,1]).all()
        for key,r in results['fits'].items():
            tags = [f'{key}_{s}' for s in (17,29,43)] if 'by_seed' in r else [key]
            hits = []
            for tag in tags:
                cmd = a[tag+'_action'].astype(int)
                mem = a[tag+'_memory']
                assert mem.dtype==np.uint8 and mem.shape==(8192,2)
                assert np.all((mem[:,0]>>4)<(mem[:,1]>>4))
                np.testing.assert_array_equal(mem,np.take_along_axis(x,mem>>4,1))
                assert cmd.min()>=0 and cmd.max()<64
                hits.append(y[np.arange(8192),cmd])
            if len(tags)>1:
                np.testing.assert_allclose(r['by_seed'],np.mean(hits,axis=1))
            np.testing.assert_allclose(r['success'],np.mean(hits))
            np.testing.assert_allclose(r['regret'],np.mean(y.max(1))-r['success'])
            per_setup[key] = np.array(hits).reshape(len(tags),64,128).mean(axis=(0,2))
            np.testing.assert_allclose(per_setup[key],a['fixture_'+key])
        for k,v in results['controls'].items():
            per_setup[k]=a['fixture_'+k]
            np.testing.assert_allclose(per_setup[k].mean(),v)
    draws = np.random.default_rng(lock['bootstrap_seed']).integers(64,size=(20000,64))
    boot = {k:v[draws].mean(axis=1) for k,v in per_setup.items()}
    pairs = results['paired'] if folder==F else {'future_regret':results['paired']}
    n = 0
    for k,comparisons in pairs.items():
        for j,reported in comparisons.items():
            d = per_setup[k]-per_setup[j]
            lo, hi = np.percentile(boot[k]-boot[j],[2.5,97.5])
            np.testing.assert_allclose([d.mean(),lo,hi],[reported[m] for m in ('delta','low','high')],atol=1e-12)
            n+=1
    print(folder.name,len(results['fits']),'arms',n,'contrasts verified')
    if folder == G:
        assert all(results['primary'][k]==pairs['future_regret'][k] for k in lock['primary'])
        names = list(read(F,'lock.json')['dev_and_training'])
        delta = np.array([per_setup['future_regret'].mean()-per_setup[k].mean() for k in names])
        differences = np.stack([boot['future_regret']-boot[k] for k in names],1)
        radius = np.quantile(np.abs(differences-delta).max(1),.95)
        print('Descriptive 95% simultaneous bootstrap band for all 15 neural comparisons, in pp')
        print('Smallest delta, worst lower endpoint and radius',100*delta.min(),100*(delta.min()-radius),100*radius)


if __name__=='__main__':
    audit(F)
    audit(G)
