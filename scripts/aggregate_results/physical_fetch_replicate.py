"""Evaluate the fixed mass-likelihood control on new physical setups."""
from time import perf_counter
import json
import numpy as np

from scripts.aggregate_results import physical_fetch_likelihood as K

H,J,P,C,F = K.H,K.J,K.P,K.C,K.F


def read():
    receipt = json.loads((C.OUT/'replicate_banks.json').read_text())
    files = [F.ROOT/f'scripts/evaluate/physical_fetch_{n}.py' for n in ('replicate','collision','length','launch')]
    assert receipt['sources']==[F.sha(p) for p in [*files,C.OUT/'replicate.md']]
    paths = [F.WORK/f'replicate_{n}.npz' for n in ('collision','length')]
    assert receipt['banks']==[F.sha(p) for p in paths]
    b,d = (dict(np.load(p)) for p in paths)
    for group in (b,d):
        np.testing.assert_array_equal(group['seed'],np.arange(26100,26148))
    assert (d['commands']%5!=0).all()
    assert (np.diff(np.sort(d['commands'],axis=2),axis=2)>0).all()
    np.testing.assert_array_equal(np.sort(d['order'],axis=1),np.tile(np.arange(80),(48,1)))
    delta = b['trace'][:,:,:,-1,6:9]-b['history'][:,None,None,-1,6:9]
    g = np.array([60,110,160,210,260])*.001
    dist = np.linalg.norm(delta[...,None,:]-g[:,None]*[1.,0.,0.],axis=-1)
    np.testing.assert_allclose(dist,b['distance'],atol=2.e-16,rtol=0)
    np.testing.assert_array_equal(b['success'],(dist<.05)&~b['violation'][...,None])
    return b,d


class Models:
    def __init__(self):
        a,at = H.read('train')
        raw = np.log(a['profiles'])
        labels = raw.reshape(-1,2)
        self.prior = labels.mean(0)
        self.physical = P.crossed(raw)
        self.geometry = P.fixture(a['history'])
        self.inversion = H.fit_inverse(H.inputs(at),labels)
        self.outcome = P.fit_outcome(self.physical,self.geometry,a['success'])
        self.xt,self.s = K.traces(at)
        self.labels = labels[:,1]
        original = json.loads((C.OUT/'likelihood.json').read_text())
        assert original['alpha']==.1 and original['power']==1.
        self.original = original['results']

    def responses(self,d):
        h = H.inputs(d)
        z,addr = H.combine(self.inversion.predict(h.reshape(-1,h.shape[-1])),d)
        x,s = K.traces(d)
        ll = K.loglike(self.xt,self.s,self.labels,x,s,.1)
        return z,addr,K.ordered(ll,d)

    def predict(self,z,addr,ll,n):
        state,mu,count = K.states(ll,addr,z,n)
        param = np.zeros((len(addr),4))
        param[:,::2] = np.where(count>0,mu/np.maximum(count,1),self.prior[0])
        param[:,1::2] = np.where(count>0,np.log(K.posterior(state,1.)),self.prior[1])
        return param

    def check(self):
        b,bt = H.read('dev')
        z,t,ll = self.responses(bt)
        for n in H.STEPS:
            x = self.predict(z,t,ll,n)
            pred = H.evaluate(self.outcome,x,P.fixture(b['history'])).argmax(1)
            np.testing.assert_array_equal(pred,self.original[str(n)]['actions']['likelihood'])

    def scores(self,b,d):
        present = P.fixture(b['history'])
        y = b['success'].reshape(-1,16,5)
        raw = P.crossed(np.log(b['profiles'])).reshape(-1,4)
        data,tags,logs = self.responses(d)
        prior = P.marginal(self.outcome,present,self.physical.reshape(-1,4)).reshape(-1,16,5)
        recent = prior.argmax(1)
        selected,_ = H.writes(data,tags,self.outcome,self.prior,self.geometry.mean(0),False)
        noises = {}
        for seed in (17,29,43):
            shifted = dict(d,motion=d['motion'].copy())
            x = shifted['motion'][...,1]
            x += np.random.default_rng(seed).normal(0,.00005,size=x.shape)
            noises[seed] = self.responses(shifted)
        by_n, report = {}, {}
        physical = J.L.factors(b['success'])
        for n in H.STEPS:
            v = dict(ceiling=physical['ceiling'],best_common=physical['best_common'],
                     state_gain=physical['joint_gain'],no_shared=physical['joint_no_common'],
                     recent=J.scores(y,recent))
            actions = dict(recent=recent.tolist())
            def add(k,param):
                pred = H.evaluate(self.outcome,param,present).argmax(1)
                actions[k] = pred.tolist()
                v[k] = J.scores(y,pred)
                err = np.abs(np.exp(param)-np.exp(raw))
                v[k+'_friction_error'] = err[:,::2].reshape(-1,18).mean(1)
                v[k+'_mass_error'] = err[:,1::2].reshape(-1,18).mean(1)
            add('private',raw)
            add('likelihood',self.predict(data,tags,logs,n))
            add('mean34',H.summarize(data[:,:n],tags[:,:n],self.prior))
            rows = np.arange(len(tags))
            pair = rows[:,None],selected[n]
            add('causal',H.summarize(data[pair],tags[pair],self.prior))
            amp = (tags[:,:n]%128).astype(int)
            first = amp.argmax(1)
            other = tags[:,:n]//128!=tags[rows,first,None]//128
            second = np.where(other.any(1),np.where(other,amp,-1).argmax(1),
                              np.argsort(-amp,axis=1,kind='stable')[:,1])
            idx = rows[:,None],np.column_stack([first,second])
            add('fast_pair',self.predict(data[idx],tags[idx],logs[idx],2))
            for seed,w in noises.items():
                add(f'noise_{seed}',self.predict(*w,n))
            v['noise'] = np.mean([v['noise_'+str(s)] for s in noises],axis=0)
            v['noise_delta'] = v['noise']-v['likelihood']
            v['headroom'] = v['ceiling']-v['likelihood']
            v['over_mean'] = v['likelihood']-v['mean34']
            v['over_pair'] = v['likelihood']-v['causal']
            v['over_fast'] = v['likelihood']-v['fast_pair']
            v['over_recent'] = v['likelihood']-v['recent']
            assert np.all(v['headroom']>=-1e-12)
            report[n] = dict(metrics=C.summarize(v),actions=actions,retained=selected[n].tolist())
            by_n[n] = v
            print(n,{s:round(float(v[s].mean())*100,2) for s in ('recent','ceiling','likelihood','headroom','mean34',
                                                              'causal','fast_pair','noise')},flush=True)
        change = {k:by_n[80][k]-by_n[5][k] for k in
                  ('recent','likelihood','causal','fast_pair','mean34','noise','likelihood_mass_error')}
        return dict(results=report,change=C.summarize(change))


if __name__=='__main__':
    start = perf_counter()
    models = Models()
    models.check()
    fit = perf_counter()-start
    print('replayed all original likelihood decisions',fit,flush=True)
    if not (C.OUT/'replicate_banks.json').is_file():
        from time import sleep
        for _ in range(300):
            if (C.OUT/'replicate_banks.json').is_file():
                break
            sleep(2)
    b,d = read()
    start = perf_counter()
    result = models.scores(b,d)
    with (C.OUT/'replicate.json').open('x') as f:
        json.dump(dict(**result,fit_and_check_seconds=fit,evaluation_seconds=perf_counter()-start,
                       source=F.sha(__file__),protocol=F.sha(C.OUT/'replicate.md'),
                       dependencies=[F.sha(f) for f in [K.__file__,H.__file__,P.__file__]]),f,allow_nan=False)
