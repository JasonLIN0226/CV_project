"""Check stored actions and matched intervals across contact-sensor experiments."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import physical_fetch_collision as J

C, F = J.C, J.F


def receipt(name):
    return json.loads((C.OUT/(name+'.json')).read_text())


def check(row, v):
    np.testing.assert_allclose(row['families'],v,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(row['mean'],np.mean(v),rtol=0,atol=1.e-12)


def run(long=False):
    b = J.read('dev')
    y = b['success'].reshape(-1,16,5)
    result = {}
    counts = {'actions':0,'intervals':0}
    jobs = [('collision_model','actions'),('bandwidth','actions'),('rich','actions'),('proprioception','logs')]
    if long:
        jobs.append(('length_model','actions'))
    for tag, key in jobs:
        z = receipt(tag)
        prefixes = {}
        assert z['source']==F.sha(Path(__file__).with_name('physical_fetch_'+('length' if tag=='length_model'
                         else 'collision' if tag=='collision_model' else tag)+'.py'))
        assert z['protocol']==F.sha(C.OUT/(tag+'.md'))
        for name,row in z['results'].items():
            metrics = row['metrics']
            for k,p in row[key].items():
                actions = np.asarray(p)
                assert actions.shape==(432,5) and actions.min()>=0 and actions.max()<16
                check(metrics[k],J.scores(y,actions))
                counts['actions']+=actions.size
            families = {k:np.asarray(t['families']) for k,t in metrics.items()}
            for k, ref in C.summarize(families).items():
                np.testing.assert_allclose(metrics[k]['ci'],ref['ci'],rtol=0,atol=1.e-12)
                check(metrics[k],families[k])
                counts['intervals']+=1
            if tag=='length_model':
                np.testing.assert_array_equal(row['actions']['full'],row['actions']['mean34'])
                for k in ('retained','known'):
                    v = np.asarray(row[k])
                    assert np.all(v[:,0]<v[:,1]) and v.min()>=0 and v.max()<int(name)
                    if k in prefixes:
                        prior, saved = prefixes[k]
                        assert np.all((v>=prior) | (v[:,:,None]==saved[:,None,:]).any(2))
                    prefixes[k] = (int(name),v)
    rich, thin = (receipt(k)['results'] for k in ('rich','thin'))
    for k, tag in [('sim','f64'),('tenth','fine'),('mm','rounded')]:
        r,t = rich[k],thin[tag]
        assert 2*r['record_bytes']==t['cap']
        thin_score = J.scores(y,np.array(t['log']['thin']['decisions']).reshape(-1,5))
        check(t['metrics']['thin'],thin_score)
        check(r['metrics']['full'],np.array(t['metrics']['full']['families']))
        vals = {a:np.array(v['families']) for a,v in r['metrics'].items()}
        assert np.all(vals['pair_bound']>=vals['causal']-1.e-12)
        v = dict(recent=vals['recent'], thin=thin_score, over_thin=vals['causal']-thin_score,
                 upper=vals['pair_bound']-thin_score, oracle_minus_thin=y.max(1).reshape(-1,45).mean(1)-thin_score)
        result[k] = C.summarize(v)
        print(k,[(name,round(100*s['mean'],2),np.round(np.array(s['ci'])*100,2).tolist())
                 for name,s in result[k].items() if name in ['over_thin','upper']])
    record = dict(checks=counts,rich=result,source=F.sha(__file__),length_checked=long)
    print(counts)
    if long:
        with (C.OUT/'joint_checks.json').open('x') as f:
            json.dump(record,f,allow_nan=False)


if __name__=='__main__':
    run(True)
