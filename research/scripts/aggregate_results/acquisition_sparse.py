"""Validate paired PushT decisions and actual work over the full sparse training run."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'runs'
OUT = RUNS/'acquisition_sparse_20261214'
SEEDS = {17:113,29:127,43:149}
ARMS = ('mixed16','cold16','mixed4','cold4')
NAMES = {'v5b':'Clean','v5c':'Distractors'}
WEIGHTS = np.random.default_rng(65433).integers(0,32,(20000,32))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(x):
    assert x.shape==(3,96) and np.isfinite(x).all()
    f = x.reshape(3,32,3).mean((0,2))
    low,high = np.percentile(f[WEIGHTS].mean(1),(2.5,97.5))
    return dict(mean=float(f.mean()),ci=[low,high],seeds=x.mean(1).tolist(),families=f.tolist())


def trace(score,q):
    losses = np.asarray(score['mse'])
    mem = np.asarray(score['retained'])
    assert np.isfinite(losses).all() and losses.shape==mem.shape==(96,int(q.max())-5,2)
    clock = np.arange(6,q.max()+1)
    live = clock[None,:]<=q[:,None]
    assert (mem[~live]==-1).all() and (losses[~live]==0).all()
    last = np.tile([0,1],(len(q),1))
    for t in clock:
        use = q>=t
        subset = mem[use,t-6]
        pool = np.column_stack((last[use],np.full(use.sum(),t-4)))
        assert (subset[:,0]<subset[:,1]).all() and (subset[:,:,None]==pool[:,None,:]).any(2).all()
        last[use] = subset
    np.testing.assert_array_equal(last,score['kept'])
    np.testing.assert_array_equal(q[:,None]-last,score['age'])
    end = losses[np.arange(len(q)),q-6].mean(1)
    early = (losses.mean(2).sum(1)-end)/(q-6)
    for k,target in [('terminal',end),('early',early),('mixed',(end+early)/2)]:
        np.testing.assert_allclose(target,score[k],rtol=2e-6,atol=2e-6)
    assert score['counts']['reader_calls']==score['counts']['active_decisions']==int(live.sum())


def check(v,seed,arm):
    folder = 'acquisition_mixed_start_20261213' if arm.startswith('mixed') or arm=='warm4' else 'acquisition_sampled_20261213'
    base = 'mixed' if arm.startswith('mixed') or arm=='warm4' else 'cold'
    sampled = base+'_mixed_sampled'
    exact = 'mixed_mixed_DP' if base=='mixed' else 'cold_mixed_DP'
    paths = 16 if arm.endswith('16') else 4
    f = OUT/v/f'{arm}_{seed}.json'
    old_path = RUNS/folder/v/f'sampled_{seed}.json'
    ref_path = RUNS/'acquisition_crossover_20261212'/v/f'crossover_{seed}.json'
    clocks = read(RUNS/'acquisition_transfer_20261212'/v/f'transfer_{seed}.json')
    x,old,ref = map(read,(f,old_path,ref_path))
    exact_path = ref_path if base=='mixed' else RUNS/'acquisition_learned_20261213'/v/f'targets_{seed}.json'
    reference = read(exact_path)
    assert exact == base+'_mixed_DP' and sampled == base+'_mixed_sampled'
    assert reference['families']==x['families'] and reference['development']==x['development']
    exact_fit = reference['fit']['arms'][exact]
    assert exact_fit['initial_sha256']==x['fit']['signature']['initial'] and exact_fit['updates']==1350
    if base=='cold':
        assert reference['fit']['order_sha256']==old['fit']['order_sha256']
        assert reference['fit']['signature']['world']==old['fit']['signature']['world']
        assert reference['fit']['signature']['train']==old['fit']['signature']['train']
    fit = x['fit']
    sig, info, scores = fit['signature'],fit['train'],x['scores']
    assert (sig['version'],sig['seed'],sig['actor'],sig['arm'])==(v,seed,SEEDS[seed],arm)
    assert all(sha(ROOT/name)==digest for name,digest in sig['source'].items())
    assert x['families']==ref['families']==old['families']==clocks['families']
    assert x['families']==[f'cog_validation_{i:03d}' for i in range(32) for _ in range(3)]
    assert x['development']==ref['development']==old['development']
    assert sig['train']==ref['fit']['signature']['train']
    assert sig['basis']==ref['fit']['signature']['train']['basis_sha256']
    assert sig['world']==ref['fit']['signature']['origin']['reader.pt']==old['fit']['signature']['world']['reader.pt']
    assert sig['initial']==old['fit']['arms'][sampled]['initial_sha256']
    assert info['order']==old['fit']['order_sha256']
    assert len(fit['checkpoint'])==64
    if base=='mixed':
        assert sig['initial']==ref['fit']['arms']['mixed_B0']['sha256']==ref['fit']['arms'][exact]['initial_sha256']
    if arm in ('cold4','warm4'):
        assert sig['gpu']=='cpu' and info['peak_bytes'] is None
        assert fit['checkpoint']==sha(ROOT/'build/acquisition_sparse_20261214'/f'{arm}_{v}_{seed}.pt')
    else:
        assert sig['gpu']==old['fit']['signature']['device']==ref['fit']['signature']['gpu']
        assert sig['torch']==old['fit']['signature']['torch']==ref['fit']['signature']['torch']
    dense = ref['fit']['training_tables']['pairs']
    queries = ref['fit']['training_tables']['queries']
    assert dense==info['dense_pairs_once']==old['fit']['observed']['pairs']
    assert queries==info['queries_per_pass']==old['fit']['observed']['queries']
    assert len(info['curve'])==len(info['cumulative'])==30 and np.isfinite(info['curve']).all()
    previous = 0
    for i,stats in enumerate(info['cumulative'],1):
        assert stats['updates']==45*i and stats['paths']==2880*i*paths
        assert stats['active_decisions']==stats['selector_calls']==stats['sampled_queries']==queries*i*paths
        assert stats['base_calls']==queries*i and queries<=stats['reader_calls']-previous<=queries*paths
        previous=stats['reader_calls']
    assert stats==info['counts']
    q=np.asarray(scores['q'])
    np.testing.assert_array_equal(q,clocks['terminal']['clocks'])
    trace(scores,q)
    compare = {'sparse':scores,'table':old['scores'][sampled],'exact':reference['scores'][exact]}
    if base=='mixed':
        compare.update(start=ref['scores']['mixed_B0'],continued=ref['scores']['mixed_mixed_CE'])
    for k,z in compare.items():
        hit = (np.array(z['kept'])==scores['kept']).all(1)
        np.testing.assert_allclose(np.array(z['terminal'])[hit],np.array(scores['terminal'])[hit],rtol=1e-5,atol=5e-5)
    record = dict(job=fit['job'],seed=seed,actor=SEEDS[seed],paths=paths,hardware=sig['gpu'],initial=sig['initial'],
                  checkpoint=fit['checkpoint'],counts=info['counts'],peak_bytes=info['peak_bytes'],seconds=info['seconds'],
                  age=np.asarray(scores['age']).mean(0).tolist(),dense=dense,ratio=stats['reader_calls']/dense,
                  table_sampling_seconds=old['fit']['arms'][sampled]['seconds'],
                  table_seconds=old['fit']['observed']['seconds'],exact_seconds=exact_fit['seconds'],exact_arm=exact,table_arm=sampled,
                  pretraining_seconds=ref['fit']['arms']['mixed_B0']['seconds'] if base=='mixed' else 0,
                  hashes={str(p.relative_to(ROOT)):sha(p) for p in (f,old_path,ref_path,exact_path)})
    return compare,record


def aggregate(v,arm):
    cells,records=zip(*(check(v,seed,arm) for seed in SEEDS))
    metrics={}
    for key in ('mixed','early','terminal'):
        values = {k:np.asarray([t[k][key] for t in cells]) for k in cells[0]}
        deltas = {'sparse_minus_'+k:values['sparse']-z for k,z in values.items() if k!='sparse'}
        metrics[key] = {k:paired(z) for k,z in {**values,**deltas}.items()}
    return dict(metrics=metrics,records=records)


def save(path,data):
    if path.exists():
        assert path.read_text()==data, path
    else:
        with path.open('x') as f:
            f.write(data)


def render(report):
    lines=['# Sparse policy gradients on PushT','',
           '[Protocol](protocol.md) · [Objective and gradient](method.md) · [Implementation stress test](stress.md)','',
           'The world model is frozen. The selector receives the four recent observations, two retained observations, ages and causal action features. Its decision changes the memory evaluated at the current and every later query. The primary statistic is greedy mixed MSE, averaged over +6 and +12 and split equally between the final query and earlier mean. Lower is better.','',
           '| Start and paths | Scene | Sparse | Table, 16 paths | Exact DP | Sparse − table [95%] | Sparse − exact [95%] |',
           '|---|---|---:|---:|---:|---:|---:|']
    def fmt(x):
        return f"{x['mean']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]"
    for arm,d in report.items():
        for v,row in d.items():
            m = row['metrics']['mixed']
            means = ' | '.join(f"{m[k]['mean']:.5f}" for k in ('sparse','table','exact'))
            lines.append(f"| {arm} | {NAMES[v]} | {means} | {fmt(m['sparse_minus_table'])} | {fmt(m['sparse_minus_exact'])} |")
    lines += ['','The four-path arms also change the sampling budget. Cold runs initialize the selector from random weights. Mixed runs inherit supervised weights trained from a dense table. The cold4 comparison uses a [local CPU run](local.md) with a different random number implementation. All archived comparators used H200. The matched exact checkpoints are `cold_mixed_DP` and `mixed_mixed_DP`. The older `cold_DP` uses terminal-only feedback and is excluded from this contrast. An interval crossing zero leaves the difference unresolved.','',
              '## Total work per fitted selector','',
              'Averages across the three paired fits. Forecasts count evaluated memory-dependent outputs after sharing exact duplicates within a minibatch. The dense implementation can reuse one table of 60,455,316 outputs. The recent backbone runs on 138,393 distinct clocks per sparse epoch and once per clock for the table. Its outputs are independent of the memory.','',
              '| Start and paths | Scene | Forecasts, 30 epochs | % of table once | Training s | H200 table + sampled s | Peak allocated MiB |',
              '|---|---|---:|---:|---:|---:|---:|']
    for arm,d in report.items():
        for v,row in d.items():
            z=row['records']
            count = np.mean([r['counts']['reader_calls'] for r in z])
            avg = lambda k: np.mean([r[k] for r in z])
            mem = f"{avg('peak_bytes')/2**20:,.0f}" if z[0]['peak_bytes'] else '—'
            lines.append(f"| {arm} | {NAMES[v]} | {count:,.0f} | {avg('ratio')*100:.1f}% | {avg('seconds'):.1f} | {avg('table_seconds')+avg('table_sampling_seconds'):.1f} | {mem} |")
    lines += ['','Counting forecasts alone cannot establish speedup. The dense implementation also shares token encodings and uses captured GPU graphs. Timings exclude input loading, world model pretraining, supervised startup and validation. Hardware and concurrent jobs differ. Peak memory is the PyTorch CUDA allocator high-water mark for training including resident inputs. Comparable dense peak memory was unavailable.','',
              '## Forecast components and individual fits','',
              '| Start and paths | Scene | World model / selector | Earlier | Final | Mixed | Oldest age | Newer age |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for arm,d in report.items():
        for v,row in d.items():
            for i,r in enumerate(row['records']):
                data = ' | '.join(f"{row['metrics'][k]['sparse']['seeds'][i]:.6f}" for k in ('early','terminal','mixed'))
                lines.append(f"| {arm} | {NAMES[v]} | {r['seed']} / {r['actor']} | {data} | {r['age'][0]:.1f} | {r['age'][1]:.1f} |")
    lines += ['','Ages count frames at the final query. The paired bootstrap averages three siblings and three matched fits within each of 32 development families, then resamples families 20,000 times with seed 65433. Intervals condition on the fitted seeds and have no multiplicity adjustment. Each run has 45–51 decisions per trajectory. The exercise tests forecast quality on the existing logged histories. It does not evaluate physical success, generalization to longer recorded episodes or the reserved confirmation split.','']
    return '\n'.join(lines)


def main(arms):
    data = {arm:{v:aggregate(v,arm) for v in NAMES} for arm in arms}
    stem = 'scores' if tuple(arms)==ARMS else 'scores_'+'_'.join(arms)
    report = render(data)
    save(OUT/(stem+'.json'),json.dumps(data,allow_nan=False))
    save(OUT/(stem+'.md'),report)
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    main(parser.parse_args().arms)
