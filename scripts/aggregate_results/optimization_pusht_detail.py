"""Paired, family-resampled summaries of B controls and mechanism diagnostics."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.aggregate_results.optimization_pusht import SEEDS, METRICS
from scripts.train_scorer.optimization_pusht_warm import write_json

CONT=('fixed','reservoir','current','hindsight')
LOSSES=('soft','regression','risk')
DELAYS=('native','increasing','shuffled')
ARMS=('B1','B2','B3','B4')


def read(path):
    return json.loads(path.read_text())


def outcomes(x):
    x=np.asarray(x,dtype=np.float64)
    hard=x[:,-1]
    return np.stack((hard[:,0],hard[:,1],hard[:,:2].mean(-1),hard[:,2],x[:,0,0],
                     np.abs(x[:,0,0]-hard[:,0])),-1)


def panel(r,epoch,pool):
    h=r['history'][epoch]
    a=np.array(h[pool])
    assert len(a)==72 and np.isfinite(a).all()
    cols=h['columns']
    return np.stack([a[:,cols.index(k)] for k in ('keep_probability','survival_if_keep','q_drop_minus_keep',
        'final_gain','early_penalty','p_drop','drop_q_minus_v','action_sensitivity','drop_gradient',
        'abs_drop_gradient','keep_survival_mass')],axis=-1)


def collect(root,kind,obj,reader,actor):
    def get(name):
        r=read(root/(name+'.json'))
        if r['reader']!=reader or r['actor']!=actor or r['variant']!=root.parent.parent.name:
            raise ValueError(root)
        return r
    base=get(f'warm_{obj}')
    columns=METRICS[:6]
    details={}
    pairs=[]
    reports={}
    values={}
    if kind=='objectives':
        for cont in CONT:
            for loss in LOSSES:
                name=cont+'_'+loss
                r=get('objective_'+obj+'_'+name)
                assert r['teacher']==base['sha256'] and r['feedback']==obj
                assert (r['continuation'],r['objective'])==(cont,loss)
                reports[name]=r
                values[name]=outcomes(r['values'])
                details[name]={k:r[k] for k in ('states','updates','fit_seconds','panel','normalizer')}
            for loss in LOSSES[1:]:
                pairs.append((cont+'_'+loss,cont+'_soft'))
        pairs += [('current_'+loss,other+'_'+loss) for other in ('reservoir','fixed','hindsight') for loss in LOSSES]
        assert len({r['panel'] for r in reports.values()})==1
        for c in CONT:
            assert len({reports[c+'_'+l]['normalizer'] for l in LOSSES})==1
    elif kind=='compute':
        r=get('compute_'+obj)
        for arm in ('B1','B3'):
            reports[arm]=get(arm+'_'+obj)
            assert reports[arm]['complete']
            values[arm]=outcomes(reports[arm]['final'])
        assert reports['B3']['metadata']['teacher']==base['sha256']
        assert abs(r['matched_mac']-r['warm_and_fit_mac'])<=.5*r['dp_step_mac']
        reports['extended']=r
        values['extended']=outcomes(r['final'])
        details={k:r[k] for k in ('additional_steps','teacher_mac','matched_mac','warm_and_fit_mac',
                                  'extra_seconds','baseline_seconds','warm_dp_seconds','teacher_cpu_seconds')}
        pairs=[('B3','extended'),('extended','B1')]
    elif kind=='delay':
        for arm in DELAYS:
            r=get(f'delay_{arm}_{obj}')
            reports[arm]=r
            assert r['arm']==arm and len(r['history'])==31 and r['objective']==obj
            details[arm]={k:r[k] for k in ('elapsed','schedule','updates','states_per_epoch','padded_states_per_epoch')}
            for dist in ('native','long'):
                values[dist+'_'+arm]=outcomes(r['history'][-1][dist])
        assert sorted(reports['increasing']['schedule'])==sorted(reports['shuffled']['schedule'])
        pairs=[(x+'_increasing',x+'_'+y) for x in ('native','long') for y in ('native','shuffled')]
    else:
        columns=('keep','survival','cost_gap','final_gain','early_penalty','p_drop','centered',
                 'sensitivity','drop_gradient','abs_drop_gradient','retained_mass')
        for arm in (ARMS if kind=='nodes' else ('B1','delay_increasing','delay_shuffled')):
            r=get(arm+'_'+obj+'_nodes')
            reports[arm]=r
            summaries=[]
            for k,h in enumerate(r['history']):
                a=h['summary']
                prev=r['history'][max(k-1,0)]['summary']
                initial=r['history'][0]['summary']
                summaries.append(dict(epoch=h['epoch'],tau=h['tau'],**a,
                    prev_rate=a['previous_recovered']/prev['wrong_mass'] if k and prev['wrong_mass']>0 else None,
                    initial_rate=a['initial_recovered']/initial['wrong_mass'] if k and initial['wrong_mass']>0 else None))
                for pool in ('standard','natural'):
                    values[f"{arm}_{pool}_{h['epoch']}"]=panel(r,k,pool)
            details[arm]=summaries
        comparisons=([('B2','B1'),('B3','B1'),('B4','B2'),('B4','B3')] if kind=='nodes' else
                     [('delay_increasing','B1'),('delay_increasing','delay_shuffled')])
        for arm,ref in comparisons:
            pairs.append((arm+'_natural_30',ref+'_natural_30'))
    first=next(iter(reports.values()))
    families=lambda rec: rec.get('families',rec.get('family'))
    for r in reports.values():
        assert r['reader_sha256']==base['reader_sha256']
        assert r['ids']==first['ids'] and families(r)==families(first)
    fam=np.asarray(families(first))
    labels,counts=np.unique(fam,return_counts=True)
    assert len(labels)==(24 if kind.endswith('nodes') else 32) and (counts==3).all()
    assert len(set(first['ids']))==len(fam)
    grouped={key:np.stack([arr[fam==f].mean(0) for f in labels]) for key,arr in values.items()}
    return labels,columns,pairs,grouped,details


def summarize(path,kind,obj,seeds):
    seed_table={}
    cells=[]
    common=None
    for reader,actor in seeds:
        folder=path/f'reader_{reader}'/f'actor_{actor}'
        labels,cols,pairs,values,details=collect(folder,kind,obj,reader,actor)
        identity=(labels.tolist(),cols,pairs,list(values))
        if common is not None and identity!=common:
            raise ValueError('Different family, metric, or contrast sets')
        common=identity
        seed_table[f'{reader}_{actor}']=dict(means={k:v.mean(0).tolist() for k,v in values.items()},details=details)
        cells.append(values)
    n=len(labels)
    counts=np.random.default_rng(20261212).multinomial(n,np.ones(n)/n,20000)/n
    blocks={k:np.mean([row[k] for row in cells],axis=0) for k in cells[0]}
    for x,y in pairs:
        blocks[x+' - '+y]=blocks[x]-blocks[y]
    stats={}
    for key,arr in blocks.items():
        if not np.isfinite(arr).all():
            raise ValueError(key)
        samples = np.einsum('ij,jk->ik', counts, arr, optimize=False) if sys.platform == 'darwin' else counts@arr
        if not np.isfinite(samples).all():
            raise ValueError(f'Invalid resamples for {key}')
        lo,hi=np.quantile(samples,[.025,.975],axis=0)
        stats[key]={k:[float(mu),float(a),float(b)] for k,mu,a,b in zip(cols,arr.mean(0),lo,hi)}
    return dict(families=labels.tolist(),columns=cols,seeds=seed_table,summary=stats,
                by_family={k:v.tolist() for k,v in blocks.items()})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--kind',choices=('objectives','delay','nodes','delay-nodes','compute'),required=True)
    parser.add_argument('--first',action='store_true')
    args=parser.parse_args()
    kind=args.kind
    seeds=([(17,17)] if args.first else [(s,s) for s in SEEDS]) if kind=='objectives' else [
        (r,s) for r in ((17,) if args.first else SEEDS) for s in SEEDS]
    label=kind+('_first' if args.first else '_all')
    intro=dict(objectives='Matched training rows and branch costs. Hindsight is a privileged continuation.',
               compute='B1 is extended to match the teacher and B3 linear multiply–accumulates within half a minibatch.',
               delay='Native and earlier displays use the same validation families. Timing can change the early targets.',
               nodes='The first 24 training families form a diagnostic panel. Natural and standardized pools are separate. '
                     'The summary shows the final natural pool. Full histories and saturation rates are in the JSON.')[
                     'nodes' if kind.endswith('nodes') else kind]
    results={}
    lines=['# PushT '+kind,'',intro,'',
           'Reader and actor pairs '+', '.join(f'({r}, {s})' for r,s in seeds)+'. '
           'Exploratory paired intervals condition on these seeds and use 20,000 family bootstrap draws. '
           'Each family stays intact across methods, variants and objectives. Lower forecast error is better.','']
    for variant in ('v5b','v5c'):
        for obj in ('terminal','dense'):
            key=variant+' '+('terminal' if obj=='terminal' else 'mixed')
            result=summarize(args.out/variant,kind,obj,seeds)
            results[key]=result
            cols=result['columns'][:4]
            lines+=['## '+key,'','| Arm or difference | '+' | '.join(cols)+' |','|---|---:|---:|---:|---:|']
            for name,vals in result['summary'].items():
                if kind.endswith('nodes') and '_natural_30' not in name:
                    continue
                fmt=lambda v: f'{v[0]:.5g} [{v[1]:.5g}, {v[2]:.5g}]'
                lines.append('| '+name+' | '+' | '.join(fmt(vals[k]) for k in cols)+' |')
            lines.append('')
    assert all(r['families']==next(iter(results.values()))['families'] for r in results.values())
    write_json(args.out/(label+'.json'),results)
    (args.out/(label+'.md')).write_text('\n'.join(lines)+'\n')
    print(label,len(results),'complete')


if __name__=='__main__':
    main()
