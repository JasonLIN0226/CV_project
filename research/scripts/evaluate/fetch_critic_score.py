"""Independent G2 replay with matched information and paired physical outcomes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

from scripts.evaluate import fetch_learned_score as neural, fetch_learned_inputs as inp
from scripts.train_scorer import fetch_critic as method
from scripts.train_scorer import fetch_learned as mlp

OUT, WORK, digest = method.OUT, method.WORK, method.digest
LOCK = OUT/'lock.json'
PROTOCOL = '98883f43586138a430cace0aafed402534c98de8473e396f06d30e70ab1547d8'
PARENT = '73b169ac56419fe109be172265a53fa4f17695672f5a1433c58eb25f96277940'
SPLIT = 'prospective_critic_evaluation'


def design():
    parent = json.loads(neural.LOCK.read_text())
    assert digest(neural.LOCK) == PARENT and neural.manifests() == parent['files']
    dev = json.loads((OUT/'dev.json').read_text())
    assert dev['weights'] == digest(WORK/'critics.npz')
    assert dev['source'] == digest(method.__file__)
    assert dev['cost'] == digest(mlp.WORK/'costs.npz')
    assert digest(OUT/'protocol.md') == PROTOCOL
    names = sorted(dev['fits'])
    assert names == sorted(f'{mode}_{k}' for mode in ('future','fixed','kl') for k in method.LOSSES)
    scores = parent['dev_and_training']
    champion = min(scores, key=lambda k:(-scores[k]['dev'],k))
    return dict(source=digest(__file__), parent=PARENT, protocol=PROTOCOL, dev=digest(OUT/'dev.json'),
                generator=digest('scripts/evaluate/fetch_critic_bank.py'), methods=names,
                reference='future_regret', primary=['fixed_regret',champion], rival=champion,
                bootstrap_seed=190916, draws=20000)


def replay(d):
    if (OUT/'actions.npz').exists() or (OUT/'results.json').exists():
        raise FileExistsError('Replay already recorded')
    inp.SPLITS[SPLIT] = (82800,190915,OUT.name)
    receipt = WORK/'physical_receipt.json'
    audit = json.loads(receipt.read_text())
    assert audit['split'] == SPLIT and audit['disjoint_seeds']
    assert audit['unique_and_disjoint_inputs'] == {'state':64,'profiles':64}
    assert audit['protocol'] == PROTOCOL
    x,y,controls,diag = inp.make_inputs(WORK/'bank.npz')
    with np.load(mlp.BASE/'pickup.npz') as data:
        t,c = data['t'],data['c']
    full = method.forecast(x,t)
    scores, stats, archive = dict(controls), {}, dict(x=x,y=y)

    def add(tag,mem):
        assert mem.shape==(8192,2) and mem.dtype==np.uint8
        address = mem >> 4
        assert np.all(address[:,0]<address[:,1])
        np.testing.assert_array_equal(np.take_along_axis(x,address,1),mem)
        metrics = method.losses(method.forecast(mem,t),y,full)
        inp.check_hindsight_bound(controls,metrics['success'],tag)
        archive[tag+'_memory'] = mem
        archive[tag+'_action'] = metrics.pop('action').astype(np.uint8)
        return metrics

    with np.load(WORK/'critics.npz') as params:
        for name in d['methods']:
            metrics = add(name,method.deploy(x,params[name]))
            scores[name] = metrics['success']
            stats[name] = {k:float(v.mean()) for k,v in metrics.items()}
            stats[name]['wins'] = int(scores[name].sum())
    for name in neural.NAMES:
        rows = []
        for seed in mlp.SEEDS:
            expected, mem = mlp.evaluate(mlp.load_model(name,seed),x,y,c,t)
            row = add(f'{name}_{seed}',mem)
            np.testing.assert_array_equal(row['success'],expected['success'])
            rows.append(row)
        scores[name] = np.mean([r['success'] for r in rows],axis=0)
        stats[name] = {k:float(np.mean([v[k] for v in rows])) for k in rows[0]}
        stats[name]['by_seed'] = [float(r['success'].mean()) for r in rows]
    draws = np.random.default_rng(d['bootstrap_seed']).integers(64,size=(d['draws'],64))
    counts = np.zeros_like(draws,dtype=float)
    np.add.at(counts,(np.arange(len(counts))[:,None],draws),1)
    for name, values in scores.items():
        archive['fixture_'+name] = values.reshape(64,128).mean(1)
    contrasts = {k:neural.paired(scores[d['reference']],v,counts) for k,v in scores.items() if k!=d['reference']}
    primary = {k:contrasts[k] for k in d['primary']}
    with (OUT/'actions.npz').open('xb') as f:
        np.savez_compressed(f,**archive)
    with (OUT/'physical_receipt.json').open('xb') as f:
        f.write(receipt.read_bytes())
    result = dict(lock=digest(LOCK),actions=digest(OUT/'actions.npz'),physical=diag,primary=primary,
                  joint_pass=all(v['low']>0 for v in primary.values()),fits=stats,paired=contrasts,
                  controls={name:float(v.mean()) for name,v in controls.items()},
                  finished_utc=datetime.now(timezone.utc).isoformat())
    neural.write_json(OUT/'results.json',result)
    print(stats['future_regret'],primary)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step',choices=['lock','replay'])
    step = p.parse_args().step
    mlp.configure()
    inputs = design()
    if step=='lock':
        neural.write_json(LOCK,dict(locked_utc=datetime.now(timezone.utc).isoformat(),**inputs))
        print(inputs['primary'])
    else:
        lock = json.loads(LOCK.read_text())
        assert inputs == {k:v for k,v in lock.items() if k!='locked_utc'}
        replay(inputs)
