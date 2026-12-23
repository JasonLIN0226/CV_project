"""Fixed query computation, last-query feedback only. Same CPU random start as cold4."""
import argparse
import json
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_sparse_local as L

R=L.R


class OnlyFinal(R.Z.SparseBatch):
    def _price(self, rows,step,memory,counts):
        prices=super()._price(rows,step,memory,counts)
        q=self.stops[rows]
        t=step+R.F.FIRST
        weight=R.Z.B.weights(q,t,True)
        final=(q==t).float()
        if not self.mixed or not torch.all(weight>0) or not torch.all(torch.isfinite(prices)):
            raise ValueError('Expected a full valid sequence of forecasts')
        # Cancel the fixed mixed coefficients in SparseBatch._rollout.
        factor=final/weight
        assert torch.equal(factor*weight,final)
        return prices*factor[:,None,None]


def train(task):
    torch.set_num_threads(1)
    v,s=R.X.W.TASKS[task]
    actor=R.A.SEEDS[s]
    file=L.CACHE/f'final4_{v}_{s}.pt'
    dest=L.OUT/v/f'final4_{s}.json'
    if file.exists() or dest.exists():
        raise FileExistsError(file)
    fitting=R.guards()
    device=torch.device('cpu')
    orig=json.loads((L.CACHE/f'cold4_{v}_{s}.json').read_text())
    sig=orig['signature']
    assert (sig['version'],sig['seed'],sig['actor'],sig['torch'],sig['gpu'])==(v,s,actor,str(torch.__version__),'cpu')
    assert all(R.A.sha(R.ROOT/k)==h for k,h in sig['source'].items())
    sig.update(arm='final4',objective='terminal')
    for p in (Path(__file__),L.OUT/'terminal_plan.md'):
        sig['source'][str(p.resolve().relative_to(R.ROOT))]=R.A.sha(p)
    root,base,adapter,meta=R.package(L.WORK,v,s,device)
    batch,targets=R.batch(L.WORK,v,'train',root,base,adapter,device)
    assert sig['train']==targets and sig['world']==meta['checkpoint_sha256']['reader.pt']
    torch.manual_seed(actor)
    net=R.F.R.Scorer()
    assert R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))==sig['initial']
    state=[p.clone() for m in (base,adapter) for p in m.parameters()]
    stream=OnlyFinal(batch.d,batch.y,batch.b,base,adapter)
    info=R.fit(net,stream,actor,4,R.A.DP.EPOCHS)
    assert all(torch.equal(p,w) and not p.requires_grad for p,w in zip([p for m in (base,adapter) for p in m.parameters()],state))
    assert info['order']==orig['train']['order']
    R.F.atomic_save(net.state_dict(),file)
    log=dict(signature=sig,train=info,job='local',checkpoint=R.A.sha(file))
    R.X.write_json(file.with_suffix('.json'),log)
    del batch,stream
    net.load_state_dict(R.A.load(file,device))
    fitting[0]=False
    validation,receipt=R.batch(L.WORK,v,'validation',root,base,adapter,device)
    scores=R.evaluate(net,validation)
    groups=json.loads((root/'groups.json').read_text())
    R.X.write_json(dest,dict(fit=log,families=groups,development=receipt,scores=scores))
    print('Complete',dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',type=int,choices=range(6),required=True)
    train(p.parse_args().task)
