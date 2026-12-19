"""Empirical likelihood of weak proprioceptive evidence, estimated on training fixtures."""
from time import perf_counter
import json
import numpy as np

from scripts.aggregate_results import physical_fetch_length as H

J, C, F, P = H.J, H.C, H.F, H.P
EDGES = np.linspace(np.log(1.2),np.log(3.),9)
CENTERS = np.exp((EDGES[1:]+EDGES[:-1])/2)
ALPHAS = (.1,1.,5.)
POWERS = (.05,.1,.25,.5,1.)


def traces(d):
    sg = np.rint(d['motion'][...,2:10,1]/.0001).astype(np.int32).reshape(-1,40,8)
    commands = np.repeat(d['commands'][:,:,None],3,axis=2).reshape(-1,40)
    return sg,commands


def loglike(x,s,labels,u,t,alpha):
    result = np.empty((*t.shape,8))
    cls = np.eye(8)[np.digitize(labels,EDGES[1:-1])]
    for amp in np.unique(t):
        rows,offset = np.nonzero(s==amp)
        unique, reverse = np.unique(x[rows,offset],axis=0,return_inverse=True)
        table = np.zeros((len(unique),8))
        np.add.at(table,reverse.reshape(-1),cls[rows])
        norm = (table+alpha)/(table+alpha).sum(0,keepdims=True)
        z = u[t==amp]
        distance = np.abs(z[:,None]-unique[None]).sum(2)
        nearest = distance==distance.min(1,keepdims=True)
        result[t==amp] = np.log((nearest @ norm)/nearest.sum(1,keepdims=True))
    assert np.isfinite(result).all()
    return result


def posterior(evidence, power):
    v = np.exp(power*(evidence-evidence.max(-1,keepdims=True)))
    return (v @ CENTERS)/v.sum(-1)


def ordered(ll,d):
    compact = ll.reshape(-1,2,3,40,8)
    z = np.concatenate([compact[:,0].repeat(3,axis=1),np.tile(compact[:,1],(1,3,1,1))],axis=2)
    return np.take_along_axis(z,d['order'][:,None,:,None],axis=2).reshape(-1,80,8)


def states(ll,tag,est,n):
    state = np.zeros((len(tag),2,8))
    mu = np.zeros((len(tag),2))
    count = np.zeros((len(tag),2),dtype=np.uint8)
    assert (state.nbytes+mu.nbytes+count.nbytes)==146*len(tag)
    for j in range(n):
        idx = np.arange(len(tag)),tag[:,j]//128
        state[idx] += ll[:,j]
        mu[idx] += est[:,j,0]
        count[idx] += 1
    return state,mu,count


def tune(d,tag,labels,target):
    x,s = traces(d)
    errors = {}
    for alpha in ALPHAS:
        raw = np.empty((len(x),40,8))
        for j in range(3):
            test = (np.arange(len(x))//6)%3==j
            raw[test] = loglike(x[~test],s[~test],labels[~test],x[test],s[test],alpha)
        z = ordered(raw,d)
        collected = [states(z,tag,z,n)[0] for n in H.STEPS]
        for p in POWERS:
            errors[(alpha,p)] = np.mean([abs(posterior(v,p)-target).mean() for v in collected])
    return min(errors,key=errors.get),{str(k):v for k,v in errors.items()}


def run():
    start = perf_counter()
    a,at = H.read('train')
    b,bt = H.read('dev')
    raw = np.log(a['profiles'])
    labels = raw.reshape(-1,2)
    _,tag = H.combine(np.zeros((len(labels),40,2)),at)
    target = P.crossed(a['profiles']).reshape(-1,4)[:,1::2]
    (alpha,power),loss = tune(at,tag,labels[:,1],target)
    print('training selection',alpha,power,flush=True)
    x,s = traces(at)
    u,t = traces(bt)
    ll = ordered(loglike(x,s,labels[:,1],u,t,alpha),bt)
    inverse = H.fit_inverse(H.inputs(at),labels)
    xt = H.inputs(bt)
    obs,tags = H.combine(inverse.predict(xt.reshape(-1,xt.shape[-1])),bt)
    model = P.fit_outcome(P.crossed(raw),P.fixture(a['history']),a['success'])
    current = P.fixture(b['history'])
    y = b['success'].reshape(-1,16,5)
    truth = P.crossed(np.log(b['profiles'])).reshape(-1,4)
    history = json.loads((C.OUT/'length_model.json').read_text())['results']
    output = {}
    for n in H.STEPS:
        earlier = history[str(n)]
        prev = earlier['metrics']
        vals = {k:np.array(prev[k]['families']) for k in ['ceiling','recent','full','causal','two_regimes']}
        state,mu,count = states(ll,tags,obs,n)
        initial = H.full_read(obs[:,:n],tags[:,:n],labels.mean(0))
        par = initial.copy()
        par[:,::2] = np.where(count>0,mu/np.maximum(count,1),labels.mean(0)[0])
        np.testing.assert_array_equal(initial[:,::2],par[:,::2])
        par[:,1::2] = np.where(count>0,np.log(posterior(state,power)),initial[:,1::2])
        score = {}
        for k,p in [('mean',initial),('likelihood',par),('correct_mass',par.copy()),('correct_mu',par.copy())]:
            if k=='correct_mass':
                p[:,1::2] = truth[:,1::2]
            if k=='correct_mu':
                p[:,::2] = truth[:,::2]
            pred = H.evaluate(model,p,current).argmax(1)
            score[k] = pred.tolist()
            vals[k] = J.scores(y,pred)
        np.testing.assert_array_equal(score['mean'],earlier['actions']['mean34'])
        vals['mass_mae'] = abs(np.exp(par[:,1::2])-np.exp(truth[:,1::2])).reshape(-1,18).mean(1)
        vals['over_mean'] = vals['likelihood']-vals['mean']
        vals['over_regimes'] = vals['likelihood']-vals['two_regimes']
        vals['over_pair'] = vals['likelihood']-vals['causal']
        vals['headroom'] = vals['ceiling']-vals['likelihood']
        vals['mass_value'] = vals['correct_mass']-vals['likelihood']
        vals['mu_value'] = vals['correct_mu']-vals['likelihood']
        output[n] = dict(metrics=C.summarize(vals),actions=score)
        print(n,{k:round(float(vals[k].mean()),4) for k in ['mass_mae','likelihood','over_mean',
              'over_pair','headroom','mass_value','mu_value']},flush=True)
    with (C.OUT/'likelihood.json').open('x') as f:
        json.dump(dict(results=output,alpha=alpha,power=power,training_mae=loss,seconds=perf_counter()-start,
                       source=F.sha(__file__),protocol=F.sha(C.OUT/'likelihood.md')),f,allow_nan=False)


if __name__=='__main__':
    run()
