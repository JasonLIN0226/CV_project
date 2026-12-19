"""Check schedule replay and marginalized likelihoods against explicit old/new combinations."""

import json
from pathlib import Path

import numpy as np

from scripts.evaluate import slide_change as C


def explicit_paths(name):
    times = {'static':(0,0), 'left':(6,0), 'right':(0,6), 'left_then_right':(3,6),
             'right_then_left':(6,3), 'both_late':(6,6)}[name]
    return np.asarray([[[3*((old if t<times[0] else now)//3)+((old if t<times[1] else now)%3)
                        for t in range(8)] for now in range(9)] for old in range(9)])


def explicit_posterior(profile, paths, tokens):
    prior = np.ones((len(tokens),len(profile),9,9))
    for column in tokens.T:
        for token in np.unique(column):
            phase = int(token)//64
            expected = profile[:,paths[...,phase*3],(int(token)//4)%16]
            prior[column==token] *= np.exp(-2.*(expected-(int(token)%4))**2)
    return prior.mean(2).reshape(len(tokens),len(profile),3,3)


def main():
    C.F.G.torch.set_num_threads(1)
    record = json.loads((C.OUT/'pilot.json').read_text())
    assert all(C.S.L.sha(C.S.L.ROOT/f)==v for f,v in record['hashes'].items())
    d = C.F.data('train')
    obs,weights,labels,reset_cases = 0,0,0,0
    rel_error = 0.
    for fold in range(4):
        test_ids = d['seed']%4==fold
        train = C.S.subset(d,~test_ids)
        test = C.S.subset(d,test_ids)
        p,tokens = C.tokens(train,test)
        for name,calendar in C.CALENDARS.items():
            paths = explicit_paths(name)
            stream = C.stream(tokens,calendar)
            for t in range(8):
                tr = tokens[:,paths[:,:,t],t]
                np.testing.assert_array_equal(tr.ravel(),stream[:,t])
                obs += tr.size
            model = C.Forecast(train,p,calendar)
            plans = C.project(model,stream)
            controls = C.Filter(model).encode(stream)
            if name=='both_late':
                state = controls.reshape(-1,9,9,2)
                assert np.all(state==state[:,:1])
                reset_cases += len(controls)
            assert plans.dtype==controls.dtype==np.uint8
            assert plans.shape==controls.shape==(len(stream),2)
            single = model.query(np.arange(192,dtype=np.uint8)[:,None]).max(1)
            coverage = C.S.coverage(stream,single)
            idx = np.arange(len(stream))
            for key,mem in [('full',stream), ('projection',plans), ('coverage',coverage)]:
                geo = np.repeat(test['geometry'],81,axis=0)
                actions = model.query(mem,geo).argmax(1)
                selected = test['y'][idx[:,None]//81,idx[:,None]%9,actions,np.arange(8)]
                family = np.array(record['results'][name]['scores'][key]['families'])[test_ids]
                np.testing.assert_array_equal(selected.reshape(len(family),-1).mean(1),family)
                labels += selected.size
                sample = mem[::17]
                exact = explicit_posterior(p,paths,sample)
                actual = model.posterior(sample)
                np.testing.assert_allclose(actual,exact,rtol=1e-12,atol=0)
                rel_error = max(rel_error,float(np.max(np.abs(actual/exact-1))))
                weights += exact.size
    summary = dict(verified_tokens=obs,replayed_outcomes=labels,posterior_entries_checked=weights,
                   full_reset_invariance=reset_cases,relative_error_max=rel_error,
                   source=C.S.L.sha(Path(__file__)),pilot=C.S.L.sha(C.OUT/'pilot.json'))
    print(summary)
    with (C.OUT/'audit.json').open('x') as f:
        json.dump(summary,f,indent=2)


if __name__=='__main__':
    main()
