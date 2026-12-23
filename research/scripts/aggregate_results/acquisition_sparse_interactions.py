"""Paired changes in the sampled-versus-exact contrast under matched physical delays."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import acquisition_sparse as G

PAIRS = {
    'Random start': ('cold16','cold_mixed_DP'),
    'Supervised start': ('mixed16','mixed_mixed_DP'),
}
METRICS = ('loss','hit')
CASES = ('native','static64','dynamic64','static192','dynamic192')


def effects(raw, metric):
    def stack(case,name):
        return np.asarray([s[case][name][metric] for s in raw],dtype=np.float64)
    results={}
    for group,(sample,exact) in PAIRS.items():
        result={case:stack(case,sample)-stack(case,exact) for case in CASES}
        for lag in ('64','192'):
            result['interference'+lag]=result['dynamic'+lag]-result['static'+lag]
            result['duration'+lag]=result['static'+lag]-result['native']
        results[group]=result
    a,b=results.values()
    results['Random minus supervised']={k:a[k]-b[k] for k in a}
    return {g:{k:G.paired(v) for k,v in x.items()} for g,x in results.items()}


def fmt(value,pct=False):
    f=lambda x:f'{100*x:+.1f}' if pct else f'{x:+.5f}'
    return f"{f(value['mean'])} [{f(value['ci'][0])}, {f(value['ci'][1])}]"


def main():
    file=G.OUT/'baselines.json'
    study=G.read(file)
    assert study['stage']=='all' and study['seeds']==list(G.SEEDS)
    assert all(G.sha(G.ROOT/k)==h for k,h in study['code'].items())
    runs=study['data']['v5c']['raw']
    for seed,row in zip(G.SEEDS,runs,strict=True):
        for arm,ref in PAIRS.values():
            comparison,record=G.check('v5c',seed,arm)
            assert record['exact_arm']==ref and row['native'][arm]['selector']==record['checkpoint']
            for a,method in ((arm,'sparse'),(ref,'exact')):
                for case in CASES:
                    assert row[case][a]['selector']==row['native'][a]['selector']
                assert row['native'][a]['kept']==comparison[method]['kept']
    data={k:effects(runs,k) for k in METRICS}
    out=dict(source=G.sha(file),script=G.sha(Path(__file__)),pairs=PAIRS,metrics=data)
    lines=['# Does visual interference change the sampled-versus-exact gap?','',
           'This post hoc comparison uses the [16-path H200 fits and their matched exact controls](baselines.md), with the same mixed training objective. Terminal forecast MSE averages +6 and +12. A negative MSE gap or positive marker-retention gap favors sampled RL. Each entry is sampled minus exact within the given start. The last column subtracts these gaps across starts.','',
           'Duration compares a static hold with the native history. Interference compares changing distractors with a static hold of exactly the same length. For example, the interference contrast is the change in sampled MSE when the extra images vary, minus the same change for exact DP.','']
    for k,title in zip(METRICS,('Final MSE','Marker retained, percentage points')):
        lines+=['## '+title,'','| Condition | Random start | Supervised start | Random minus supervised |',
                '|---|---:|---:|---:|']
        for case in ('native','static192','dynamic192','duration192','interference192','static64','dynamic64','duration64','interference64'):
            lines.append('| '+case.replace('192',' +192').replace('64',' +64')+' | '+' | '.join(
                fmt(x[case],k=='hit') for x in data[k].values())+' |')
        lines.append('')
    lines+=['Each contrast is formed on paired histories before averaging siblings and the same three fitted seeds within family. Percentile intervals use 20,000 draws of 32 families at seed 65433. These conditional intervals do not include uncertainty from refitting, and do not adjust for multiple comparisons. All comparisons reuse public development episodes.','']
    text='\n'.join(lines)
    G.save(G.OUT/'interactions.md',text)
    G.save(G.OUT/'interactions.json',json.dumps(out,allow_nan=False))
    print(text)


if __name__=='__main__':
    main()
