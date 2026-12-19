"""Independent CPU four-path training from random initialization on the A6 inputs."""
from pathlib import Path
import argparse
import json

import torch

from scripts.train_scorer import acquisition_sparse_run as R

OUT = R.ROOT/'runs/acquisition_sparse_20261214'
WORK = R.ROOT/'build/acquisition_crossover_local_20261212'
CACHE = R.ROOT/'build/acquisition_sparse_20261214'


def main(task):
    torch.set_num_threads(1)
    version, seed = R.X.W.TASKS[task]
    actor = R.A.SEEDS[seed]
    dest = OUT/version/f'cold4_{seed}.json'
    file = CACHE/f'cold4_{version}_{seed}.pt'
    if file.exists() or dest.exists():
        raise FileExistsError(file)
    dest.parent.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    fitting = R.guards()
    device = torch.device('cpu')
    root,base,adapter,meta = R.package(WORK,version,seed,device)
    training,labels = R.batch(WORK,version,'train',root,base,adapter,device)
    frozen = [p.clone() for m in (base,adapter) for p in m.parameters()]
    torch.manual_seed(actor)
    net = R.F.R.Scorer()
    initial = R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))
    code = [Path(m.__file__) for m in (R,R.Z,R.A,R.A.DP,R.X,R.X.B,R.T,R.X.P,R.F,R.F.R,R.X.W)]
    code.extend([Path(__file__),OUT/'protocol.md',OUT/'local.md'])
    stamp = dict(seed=seed,actor=actor,version=version,arm='cold4',initial=initial,
                 world=meta['checkpoint_sha256']['reader.pt'],
                 source={str(p.resolve().relative_to(R.ROOT)):R.A.sha(p) for p in code},
                 gpu='cpu',torch=str(torch.__version__),train=labels,basis=meta['bases'])
    log = R.fit(net,training,actor,4,R.A.DP.EPOCHS)
    assert all(torch.equal(a,b) and not a.requires_grad for a,b in zip(
        [p for m in (base,adapter) for p in m.parameters()],frozen))
    R.F.atomic_save(net.state_dict(),file)
    trained = dict(signature=stamp,train=log,job='local',checkpoint=R.A.sha(file))
    R.X.write_json(file.with_suffix('.json'),trained)
    del training
    net.load_state_dict(R.A.load(file,device))
    fitting[0] = False
    validation,receipt = R.batch(WORK,version,'validation',root,base,adapter,device)
    results = R.evaluate(net,validation)
    groups = json.loads((root/'groups.json').read_text())
    assert len(groups)==96 and len(set(groups))==32
    R.X.write_json(dest,dict(fit=trained,families=groups,development=receipt,scores=results))
    print('Complete',dest,sum(results['mixed'])/96)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task',type=int,choices=range(6),required=True)
    main(p.parse_args().task)
