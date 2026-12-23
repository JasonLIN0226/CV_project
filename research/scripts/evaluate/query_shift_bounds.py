"""Post-hoc validation-only memory capacity bounds. Never used for fitting."""
import sys
import torch
from scripts.train_scorer import query_shift_common as C
from scripts.evaluate.query_shift_controls import collapse, A, X, FIRST


@torch.inference_mode()
def run(args):
    sys.addaudithook(A.block_private)
    d,y,b,base,adapter,_,_ = C.load(args,'validation',torch.device('cpu'))
    q = d['q']
    rows = torch.arange(len(q))
    shape = (len(q), int(q.max())-FIRST+1, 2)
    path, free, masked_full = (torch.zeros(shape) for _ in range(3))
    best, successor = {}, {}
    future = 0.
    calls = 0
    for t in range(int(q.max()),FIRST-1,-1):
        r = rows[q>=t]
        times = torch.full_like(r,t)
        x = dict(q=times,p=d['p'][r],actions=d['actions'][r],
                 y=y['y'][r,t],squared=y['squared'][r,t])
        table, n = A.terminal_table(x,b,base,adapter)
        calls += n
        cost = table.mean(-1)
        free[r,t-FIRST] = table[torch.arange(len(r)), cost.argmin(1)]
        current = torch.zeros((len(q),cost.shape[1]))
        current[r] = cost
        post = X.B.weights(q,t,True)[:,None]*current + future
        branch = A.DP.geometry(t,q.device)[3]
        future, arg = post[:,branch].min(-1)
        successor[t] = branch[None].expand(len(q),-1,-1).gather(-1,arg[...,None]).squeeze(-1)
        best[t] = table
        ctx = A.context(d,r,times)
        idx,mask = A.slot_indices(times,'full')
        mask &= (q[r]==t)[:,None]
        pred = base(ctx)+adapter(ctx,A.slots(d,r,times,idx,mask),mask)
        masked_full[r,t-FIRST] = A.mse(pred,x['y'],x['squared'],b)
    state = torch.zeros_like(q)
    for t in sorted(successor):
        r = rows[q>=t]
        state[r] = successor[t][r,state[r]]
        path[r,t-FIRST] = best[t][torch.arange(len(r)),state[r]]
    actual, relaxed = collapse(q,path), collapse(q,free)
    torch.testing.assert_close(torch.tensor(actual['mixed']),future[:,0],atol=2e-6,rtol=1e-5)
    if (torch.tensor(relaxed['mixed'])>future[:,0]+2e-6).any():
        raise ValueError('Inconsistent lower bounds')
    methods = dict(hindsight_path=actual, hindsight_reset=relaxed,
                   masked_early_full_final=collapse(q,masked_full))
    C.save(args,'bounds',methods,dict(pairs=calls,privileged=True,posthoc=True))


if __name__ == '__main__':
    run(C.parser().parse_args())
