"""Match the CPU four-path fit, changing only its starting weights."""
import argparse
import json
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_sparse_local as L

R=L.R


def train(task):
    torch.set_num_threads(1)
    version, seed = R.X.W.TASKS[task]
    actor = R.A.SEEDS[seed]
    file = L.CACHE/f'warm4_{version}_{seed}.pt'
    dest = L.OUT/version/f'warm4_{seed}.json'
    if file.exists() or dest.exists():
        raise FileExistsError(file)
    fitting = R.guards()
    cpu=torch.device('cpu')
    cold=json.loads((L.CACHE/f'cold4_{version}_{seed}.json').read_text())
    sig=cold['signature']
    assert sig['gpu']=='cpu' and sig['torch']==str(torch.__version__)
    assert (sig['version'],sig['seed'],sig['actor'])==(version,seed,actor)
    assert all(R.A.sha(R.ROOT/p)==h for p,h in sig['source'].items())
    frozen=L.CACHE/'weights'/version/str(seed)/'mixed_B0.pt'
    root,base,adapter,meta = R.package(L.WORK,version,seed,cpu)
    train_batches,labels = R.batch(L.WORK,version,'train',root,base,adapter,cpu)
    assert labels==sig['train'] and meta['checkpoint_sha256']['reader.pt']==sig['world']
    torch.manual_seed(actor)
    net=R.F.R.Scorer()
    assert R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))==sig['initial']
    net.load_state_dict(R.A.load(frozen,cpu))
    sig.update(arm='warm4', initial=R.A.sha(frozen))
    for p in (Path(__file__),L.OUT/'paired_cpu_plan.md'):
        sig['source'][str(p.resolve().relative_to(R.ROOT))]=R.A.sha(p)
    state=[p.clone() for m in (base,adapter) for p in m.parameters()]
    info=R.fit(net,train_batches,actor,4,R.A.DP.EPOCHS)
    assert info['order']==cold['train']['order']
    assert all(torch.equal(p,w) and not p.requires_grad for p,w in zip([p for m in (base,adapter) for p in m.parameters()],state))
    R.F.atomic_save(net.state_dict(),file)
    log=dict(signature=sig,train=info,job='local',checkpoint=R.A.sha(file))
    R.X.write_json(file.with_suffix('.json'),log)
    del train_batches
    net.load_state_dict(R.A.load(file,cpu))
    fitting[0]=False
    original=json.loads((R.ROOT/'runs'/R.CROSS/version/f'crossover_{seed}.json').read_text())
    assert sig['initial']==original['fit']['arms']['mixed_B0']['sha256']
    validation,receipt=R.batch(L.WORK,version,'validation',root,base,adapter,cpu)
    scores=R.evaluate(net,validation)
    groups=json.loads((root/'groups.json').read_text())
    assert groups==original['families'] and receipt==original['development']
    R.X.write_json(dest,dict(fit=log,families=groups,development=receipt,scores=scores))
    print('Complete',dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',type=int,choices=range(6),required=True)
    train(p.parse_args().task)
