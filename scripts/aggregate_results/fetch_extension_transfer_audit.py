"""Audit load interventions, retentions, rollout labels and the upper bound from archived outcomes."""

import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results import fetch_extension as f

X, OUT, L = f.X, f.OUT, f.L


def reconstruct(current, train, order):
    edges = np.quantile(train['dx'].reshape(-1,16), np.arange(1,8)/8, axis=0)
    assert np.all(np.sort(order,axis=1) == np.arange(3)[None,:,None])
    x = np.empty((48,3,3,8), np.uint8)
    for i, track, rep, probe in np.ndindex(x.shape):
        index = track*3 + order[i,rep,probe]
        trace = current['probes'][i,index,probe]
        cmd = int(current['ids'][i,probe])
        assert trace[0,-1] == L.SPEEDS[cmd] and cmd != 1
        dx, dy = trace[-1,3:5]-current['recent'][i,index,3:5]
        x[i,track,rep,probe] = 16*cmd + 2*np.searchsorted(edges[:,cmd],dx,side='right') + int(dy>=0)
    return x


def verify(current, model, d, x, report):
    y = current['success'].reshape(48,3,3,16,15)
    i,t,o,l,g = np.indices((48,3,3,3,15))
    checked = 0
    for key, row in report['records'].items():
        a = np.asarray(row['actions'])
        outcomes = y[i,t,l,a,g]
        np.testing.assert_allclose(outcomes.mean((1,2,3,4)), report['scores'][key]['families'], atol=1e-12)
        checked += outcomes.size
        if key in ('middle','full','causal','belief','reactive'):
            value = np.mean([y[i,t,l,a[i,k,o,l,g],g] for k in range(3)], axis=(0,2,3,4,5))
            np.testing.assert_allclose(value, report['scores'][key+'_independent']['families'], atol=1e-12)
        if key in ('causal','middle','fifo','first'):
            mem = np.asarray(row['memory']).reshape(48,3,3,2)
            assert np.all(mem[...,0] != mem[...,1])
            assert np.all((mem[...,None] == x[...,None,:]).any(-1))
            for load in range(3):
                pred = model.predict(mem.reshape(-1,2),d[:,:,:,load].reshape(432,-1)).argmax(1)
                np.testing.assert_array_equal(pred.reshape(48,3,3,15),a[:,:,:,load])
    shared, personal = np.zeros((48,3,3)), np.zeros((48,3,3,3))
    for pair in f.PAIRS:
        mem = x[..., pair].reshape(432, 2)
        correct = []
        for load in range(3):
            pred = model.predict(mem,d[:,:,:,load].reshape(432,-1)).argmax(1).reshape(48,3,3,15)
            outcome = y[i[:,:,:,load],t[:,:,:,load],load,pred,np.arange(15)]
            correct.append(outcome.sum(-1))
        correct = np.stack(correct,-1)
        personal = np.maximum(personal,correct)
        shared = np.maximum(shared,correct.sum(-1))
    np.testing.assert_allclose(personal.mean((1,2,3))/15,report['scores']['load_bound']['families'])
    np.testing.assert_allclose(shared.mean((1,2))/45,report['scores']['shared_bound']['families'])
    return dict(chosen_outcomes=checked, pair_outcomes=28*i.size, states=x.size//8)


def main():
    report = json.loads((OUT/'transfer.json').read_text())
    params = json.loads((OUT/'calibration.json').read_text())['selected']
    train, obs = f.training()
    current = dict(np.load(f.BUILD/'matched.npz'))
    x = reconstruct(current,train,np.array(report['assignment']))
    recent = current['trace'][:,:,0,3:7,:6]
    raw = f.fit.neighbor_distance(obs['recent'],recent,'response_motion')
    d = np.broadcast_to(raw.reshape(48,3,1,3,-1),(48,3,3,3,864))
    output = {}
    for mode in ('frozen','marginal'):
        model = f.Decoder(train,obs['y'],params)
        if mode == 'marginal':
            probs = np.exp(-model.alpha*model.error)
            avg = (probs[:,0::3]+probs[:,1::3]+probs[:,2::3])/3
            model.error = -np.log(avg.repeat(3,1))/model.alpha
        output[mode] = verify(current,model,d,x,report[mode])
    with (OUT/'transfer_audit.json').open('x') as fh:
        json.dump(dict(**output, source=L.sha(Path(__file__)), inputs=L.sha(OUT/'transfer.json')),fh)
    print(output)


if __name__ == '__main__':
    main()
