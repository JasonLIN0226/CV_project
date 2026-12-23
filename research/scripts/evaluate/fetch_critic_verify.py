"""Re-probe and execute the primary acts in the simulator without stored observations."""
import json
from time import perf_counter

import numpy as np
import torch

from scripts.evaluate import fetch_critic_score as score
from scripts.evaluate import fetch_learned_verify as verify
from scripts.evaluate.fetch_pairing_grades import STOCK, M
from scripts.train_scorer import fetch_learned as net

OUT, WORK = score.OUT, score.WORK


@torch.inference_mode()
def verify_primary():
    start = perf_counter()
    lock = json.loads(score.LOCK.read_text())
    assert score.design() == {k:v for k,v in lock.items() if k!='locked_utc'}
    report = json.loads((OUT/'results.json').read_text())
    assert score.digest(OUT/'actions.npz') == report['actions']
    assert score.digest(score.LOCK) == report['lock']
    score.inp.SPLITS[score.SPLIT] = (82800,190915,OUT.name)
    meta, rng, receipt = score.inp._audit(WORK/'bank.npz')
    assert rng==190915 and meta['mujoco']==M.mj.__version__
    order = np.random.default_rng(rng).random((64,128,2,16)).argsort(-1)[:,0,:,:8]
    table, _, centers, shift, scale = score.inp._constants()
    lookup = verify.byte_features(centers)
    rival = lock['rival']
    networks = {f'{rival}_{seed}':net.load_model(rival,seed) for seed in net.SEEDS}
    with np.load(WORK/'critics.npz') as file:
        tables = {name:-file[name] for name in ('future_regret','fixed_regret')}
    with np.load(WORK/'bank.npz') as file:
        bank = {k:file[k] for k in file.files}
    with np.load(OUT/'actions.npz') as file:
        recorded = {k:file[k] for k in file.files if k in ('x','y') or k.startswith(tuple(tables)+tuple(networks))}
    env = M.env()
    rows = []
    for i, seed in enumerate(meta['seeds']):
        ref = {k:v[i] for k,v in bank.items()}
        assert seed==ref['seed']
        profiles = STOCK[None]*np.random.default_rng(seed+140633).uniform(.97,1.03,(2,16,2))
        np.testing.assert_array_equal(profiles,ref['profiles'])
        config = (table,centers,shift,scale,lookup,tables['future_regret'])
        x, m, actions, effort = verify.probe(env,seed,order[i],profiles,ref,
                                              dict(networks,future_regret=None),config)
        # The other table receives the same sequence of freshly measured bytes.
        other = np.empty(0,np.uint8)
        for j, token in enumerate(x):
            other = verify.retain(other,token,j,None,lookup,tables['fixed_regret'])
        m['fixed_regret'] = other
        actions['fixed_regret'] = verify.command(other,table)
        live = verify.deliveries(env,seed,order[i],profiles,ref,actions)
        np.testing.assert_array_equal(x,recorded['x'][128*i])
        for name,a in actions.items():
            np.testing.assert_array_equal(m[name],recorded[name+'_memory'][128*i])
            assert a==recorded[name+'_action'][128*i]
            assert live[a]['success']==recorded['y'][128*i,a]
        rows.append(dict(seed=seed,actions=actions,branches=live,probe_effort=effort))
    return dict(sealed_inputs=receipt,lock=report['lock'],actions=report['actions'],
                code=net.digest(__file__),shared_probe_code=net.digest(verify.__file__),
                fixtures=len(rows),probes=16*len(rows),logical_commands=sum(len(r['actions']) for r in rows),
                unique_deliveries=sum(len(r['branches']) for r in rows),inventory_index=0,
                matched=True,seconds=perf_counter()-start,rows=rows)


if __name__=='__main__':
    net.configure()
    result = verify_primary()
    score.neural.write_json(OUT/'physical_verification.json',result)
    print({k:v for k,v in result.items() if k!='rows'})
