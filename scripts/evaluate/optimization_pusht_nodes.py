"""Reach, probability and remaining-cost contrasts on a fixed training panel."""
import time

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_warm import load, parse, write_json

F, DP = B.F, B.DP
EPOCHS = (0,1,2,5,10,15,20,25,30)
TOLERANCE = 1e-6


def transitions(p, branch, mass, n_post):
    result = mass.new_zeros((len(mass),n_post))
    result.scatter_add_(1,branch.reshape(1,-1).expand(len(mass),-1),(p*mass[...,None]).flatten(1))
    return result


@torch.no_grad()
def panel(model, d, costs, rows, marker, mixed, tau, previous=None, initial=None,
          parameter_gradient=False):
    device = rows.device
    n = len(rows)
    q = d['q'][rows]
    last = (marker * torch.arange(marker.shape[1], device=device)).amax(1)
    if ((last < 2) | (last + F.P.R > q)).any():
        raise ValueError('No eligible final cue')
    future = 0.
    nodes = {}
    for t in range(int(q.max()),F.FIRST-1,-1):
        logits, branch = B.scores(model,d,rows,t)
        p = (logits/tau).softmax(-1)
        i, j = F.pairs(t-F.P.R+1,device)
        final = (q==t)[:,None]
        early = ((q>t)/(q-F.FIRST).clamp_min(1))[:,None]
        price = costs[t][rows]
        immediate = torch.stack((price*final,price*early,final*((i==last[:,None])|(j==last[:,None]))),-1)
        children = (immediate+future)[:,branch]
        future = (children*p[...,None]).sum(2)
        Q = children[...,0]
        if mixed:
            Q = torch.where((q==F.FIRST)[:,None,None],Q,children[...,:2].mean(-1))
        nodes[t] = (p,Q,children)
    columns = ('visits','present','keep_probability','p_drop','other_keep','q_drop_minus_keep',
               'final_gain','early_penalty','survival_if_keep','drop_gradient','abs_drop_gradient',
               'keep_survival_mass','drop_q_minus_v','p_times_centered','action_sensitivity',
               'entropy','first_pool_reach') + tuple(
               f'{k}_{j}' for k in ('probability','centered','gradient','magnitude',
                                     'final_centered','early_centered') for j in range(3))
    arrival = torch.zeros((n,len(columns)),device=device)
    standard = torch.zeros_like(arrival)
    mass = torch.ones((n,1),device=device)
    totals = torch.zeros(11,device=device)
    snapshot = {}
    if parameter_gradient:
        model.zero_grad(set_to_none=True)
    step_norms=[]
    evidence=[]
    for t in sorted(nodes):
        p, Q, children = nodes.pop(t)
        i,j,idx,branch = DP.geometry(t, device)
        active = (q>=t)[:,None]
        reach = mass*active
        best = Q.amin(-1)
        greedy = p.argmax(-1)
        excess = Q.gather(-1,greedy[...,None])[...,0]-best
        wrong = (excess>TOLERANCE)&(p.amax(-1)>.95)&active
        wrong_mass = reach*wrong
        snapshot[t] = (wrong_mass, Q-best[...,None])
        delta = Q - (p*Q).sum(-1,keepdim=True)
        grad = reach[...,None]*p*delta/tau
        if parameter_gradient:
            with torch.enable_grad():
                logits,_=B.scores(model,d,rows,t)
                contributions=torch.autograd.grad(logits,tuple(model.parameters()),grad/n)
            step_norms.append(float(sum(x.square().sum() for x in contributions).sqrt()))
            for param,g in zip(model.parameters(),contributions):
                if param.grad is None:
                    param.grad=g
                else:
                    param.grad.add_(g)
        entropy = -(p*p.clamp_min(1e-30).log()).sum(-1)
        current = marker[:,i]|marker[:,j]
        evidence.append([t,float(reach.sum()),float((reach*current).sum()),
                         float((reach*((last[:,None]==i)|(last[:,None]==j))).sum())])
        totals[:7] += torch.stack((reach.sum(),wrong_mass.sum(),(reach*entropy).sum(),
                                   grad.abs().sum(),(reach*current).sum(),(reach*excess).sum(),
                                   (reach*(p.amax(-1)>.95)).sum()))
        for off,ref in ((7,previous),(9,initial)):
            if ref is not None:
                weight, old_delta = ref[t]
                totals[off] += (weight*(excess<=TOLERANCE)).sum()
                totals[off+1] += (weight*(old_delta.gather(-1,greedy[...,None])[...,0]<=TOLERANCE)).sum()
        cue_at = (last+F.P.R==t)[:,None]
        keep = children[:,:,:2].mean(2)
        drop = children[:,:,2]
        stats = torch.stack((torch.ones_like(reach),current.float(),p[...,:2].sum(-1),
                             p[...,2],p[...,0], Q[...,2]-Q[...,:2].mean(-1),drop[...,0]-keep[...,0],
                             keep[...,1]-drop[...,1],keep[...,2],p[...,2]*delta[...,2]/tau,
                             (p[...,2]*delta[...,2]/tau).abs(),(p[...,:2]*children[:,:,:2,2]).sum(-1),
                             delta[...,2],p[...,2]*delta[...,2],p[...,2]*(1-p[...,2])/tau,
                             entropy,reach[:,:1].expand_as(reach)),-1)
        components=children[...,:2]
        centered=components-(p[...,None]*components).sum(2,keepdim=True)
        scaled=p*delta/tau
        stats=torch.cat((stats,p,delta,scaled,scaled.abs(),centered[...,0],centered[...,1]),-1)
        arrival += ((reach*cue_at)[...,None]*stats).sum(1)
        standard += cue_at*stats[:,0]
        mass = transitions(p,branch,mass,costs[t].shape[1])
    torch.testing.assert_close(arrival[:,0],torch.ones(n,device=device),atol=2e-5,rtol=1e-5)
    torch.testing.assert_close(future[:,0,2],arrival[:,11],atol=2e-5,rtol=1e-5)
    den = totals[0]
    stats = dict(zip(('visits','wrong_mass','entropy','abs_grad_sum','cue_mass','greedy_regret',
                     'confident_mass','previous_recovered','previous_original_best','initial_recovered',
                     'initial_original_best'),totals.tolist()))
    stats['wrong_rate'] = stats['wrong_mass']/stats['visits']
    stats['mean_entropy'] = stats['entropy']/stats['visits']
    stats['n'] = n
    if parameter_gradient:
        stats['parameter_norm_before_clipping']=float(sum(
            w.grad.square().sum() for w in model.parameters()).sqrt())
        stats['sum_of_clock_norms']=sum(step_norms)
        stats['per_clock_parameter_norm']=step_norms
    accepted=arrival[:,2]
    delay=q-F.P.R-last
    by_delay={}
    for length in torch.unique(delay).tolist():
        sel=delay==length
        a=arrival[sel]
        den=float(accepted[sel].sum())
        by_delay[str(length)]=dict(episodes=int(sel.sum()),natural=a.mean(0).tolist(),
            standard=standard[sel].mean(0).tolist(),conditional_survival=float(a[:,11].sum())/den if den else None)
    return dict(natural=arrival.tolist(),standard=standard.tolist(),columns=columns,
                delay=delay.tolist(),by_delay=by_delay,evidence=evidence,
                initial=future[:,0].tolist(),summary=stats), snapshot


def diagnose(args):
    root, out, directory, data, d, ids, _, meta = load(args)
    device = d['q'].device
    costs = DP.tables(directory,data,device)
    fam = data['family']
    ix = ids[np.isin(fam[ids],np.unique(fam[ids])[:24])]
    rows = torch.as_tensor(ix,device=device)
    marker = torch.as_tensor(data['marker'][ix],device=device)
    model = F.R.Scorer().to(device).eval()
    for obj in args.objectives:
        for arm in args.arms:
            start = time.monotonic()
            name = arm+'_'+obj
            target = out/(name+'_nodes.json')
            if target.exists():
                continue
            initial = previous = None
            history = []
            for epoch in EPOCHS:
                path = root/name/f'epoch_{epoch:02d}.pt'
                model.load_state_dict(torch.load(path,weights_only=True,map_location=device))
                tau = B.temperature(arm,max(epoch-1,0))
                stats, snapshot = panel(model,d,costs,rows,marker,obj=='dense',tau,previous,initial,
                                        parameter_gradient=True)
                if initial is None:
                    initial = snapshot
                previous = snapshot
                history.append(dict(epoch=epoch,tau=tau,**stats))
                print(name,epoch,stats['summary']['wrong_rate'],np.mean(stats['natural'],axis=0)[[2,5,8,9]])
            write_json(target,dict(**meta,history=history,ids=data['id'][ix].tolist(),family=fam[ix].tolist(),
                                   seconds=time.monotonic()-start))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('--arms',nargs='+',default=['B1','B2','B3','B4'])
    parser.add_argument('--objectives',nargs='+',default=['terminal','dense'])
    diagnose(parser.parse_args())
