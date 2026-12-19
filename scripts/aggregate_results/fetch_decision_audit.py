"""Descriptive diagnostics only. Never consumed by model fitting or model selection."""
import argparse
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results.fetch_pairing_costs import BASE, forecast
from scripts.train_scorer.fetch_learned import digest, SEEDS


def analyze(folder):
    report = json.loads((folder/'results.json').read_text())
    name = folder/'actions.npz'
    assert report['actions'] == digest(name)
    with np.load(BASE/'pickup.npz') as data:
        table = data['t']
    results = {}
    with np.load(name) as data:
        x, y = data['x'],data['y']
        for method in list(report['fits']) + (['dp'] if 'dp_action' in data else []):
            prefixes = [method] if method+'_action' in data else [f'{method}_{s}' for s in SEEDS]
            measures = []
            for tag in prefixes:
                m, a = data[tag+'_memory'], data[tag+'_action']
                np.testing.assert_array_equal(m,np.take_along_axis(x,m >> 4,1))
                q = forecast(m,table)
                np.testing.assert_array_equal(q.argmax(1),a)
                pair = m >> 4
                both = (pair[:,0]<8) & (pair[:,1]>=8)
                addressed = (pair[:,0]==a//8) & (pair[:,1]==8+a%8)
                unique = (q==q.max(1)[:,None]).sum(1)==1
                hit = y[np.arange(len(x)),a].astype(bool)
                measures.append(dict(mixed_roles=both,uses_both=addressed,tie=~unique,
                    success=hit,unique_success=hit&unique,uses_both_success=hit&addressed,
                    uses_neither=((pair!=a[:,None]//8)&(pair!=8+a[:,None]%8)).all(1)))
            values = {k:float(np.mean([d[k] for d in measures])) for k in measures[0]}
            expected = report['controls']['dp'] if method=='dp' else report['fits'][method]['success']
            assert np.isclose(values['success'],expected)
            results[method]=values
    with (folder/'diagnostics.json').open('x') as f:
        json.dump(dict(source=digest(__file__), actions=report['actions'], metrics=results),f,indent=2)
    for key, r in results.items():
        print(key,*(round(100*r[k],2) for k in ('mixed_roles','uses_both','tie','success')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    analyze(p.parse_args().folder)
