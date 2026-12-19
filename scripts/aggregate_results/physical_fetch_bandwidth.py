"""Check calibration at deployed memory length with training families only."""
import json
from itertools import combinations
import numpy as np

from scripts.aggregate_results import physical_fetch_impulse as I

J, C, F = I.J, I.C, I.F


class Conditional:
    def __init__(self, models):
        self.models = models
        self.calls = 0
        self.y = models[2].y

    def predict(self, x):
        self.calls += len(x)
        return self.models[x.shape[1]].predict(x)


def run():
    a,b = (I.read(s) for s in ('train','dev'))
    prior = json.loads((C.OUT/'impulse_controls.json').read_text())['results']
    models, history = {}, {}
    for n in (2,3,8,16):
        bins,x,y = I.measured(a,a,'joint',1,.1,n)
        model, cv = I.model_for(bins,x,y,True)
        models[n] = model
        history[n] = dict(gamma=model.gamma, training=cv)
    print('bandwidths',[(k,m.gamma) for k,m in models.items()])
    pred = Conditional(models)
    results, raw = {}, {}
    for n in (8,16):
        r = prior[f'{n}_joint_1_0.1']
        _,x,y = I.measured(a,b,'joint',1,.1,n)
        metrics, answers = {}, {}
        for k,p in r['logs'].items():
            np.testing.assert_allclose(J.scores(y,np.array(p)), r['metrics'][k]['families'])
        for k in ('full','recent','gru','stream','causal','pair_bound'):
            metrics['old_'+k if k in ('causal','pair_bound') else k] = np.array(r['metrics'][k]['families'])
        np.testing.assert_array_equal(pred.predict(x).argmax(1),r['logs']['full'])
        def save(k,p):
            metrics[k] = J.scores(y,p)
            answers[k] = p.tolist()
        idx = x.astype(int)//16%8
        rules = C.simple(x)
        rules['fastest'] = C.select_by(idx)
        rules['medium_fast'] = C.select_by(-np.minimum(abs(idx-3),abs(idx-6)))
        rules['contact'] = rules['first']
        rules['high_response'] = rules.pop('motion')
        rules.update({f'balanced_{i}':J.balanced(x,i) for i in range(8)})
        for k,sel in rules.items():
            save(k,pred.predict(np.take_along_axis(x,sel,axis=1)).argmax(1))
        for k,known in [('causal',False),('hindsight',True)]:
            p,mem = C.reference(pred,x,known)
            assert mem.nbytes==len(mem)*2
            save(k,p)
        pairs = np.array(list(combinations(range(n),2)))
        opts = pred.predict(x[:,pairs].reshape(-1,2)).argmax(1).reshape(len(x),-1,5)
        metrics['pair_bound'] = np.take_along_axis(y,opts,axis=1).mean(2).max(1).reshape(-1,9).mean(1)
        best = max([*rules,'stream','gru','recent'],key=lambda k:metrics[k].mean())
        metrics['over_control'] = metrics['causal']-metrics[best]
        metrics['potential'] = metrics['pair_bound']-metrics[best]
        metrics['change'] = metrics['causal']-metrics['old_causal']
        assert (metrics['pair_bound']+1e-10>=metrics['causal']).all()
        raw[n] = metrics
        print(n,best,{k:round(100*metrics[k].mean(),2) for k in
                       ('old_causal','causal','hindsight','gru','over_control','potential','change')})
        results[n] = dict(best=best,metrics=C.summarize(metrics),actions=answers)
    delta = {k:raw[16][k]-raw[8][k] for k in ('recent','full','old_causal','causal','hindsight','gru','pair_bound','change')}
    with (C.OUT/'bandwidth.json').open('x') as f:
        json.dump(dict(training=history,results=results,extra_probes=C.summarize(delta),
                       source=F.sha(__file__),protocol=F.sha(C.OUT/'bandwidth.md')),f,allow_nan=False)


if __name__=='__main__':
    run()
