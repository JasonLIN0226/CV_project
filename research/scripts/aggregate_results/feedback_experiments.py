"""Aggregate matched forecast and actuation results at their independent sampling units."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SEEDS=(17,29,43)
NBOOT=20000


def paired(units,a,b):
    change=np.asarray(a,float)-np.asarray(b,float)
    blocks=np.stack([change[np.asarray(units)==u].mean(0) for u in np.unique(units)])
    rng=np.random.default_rng(7001)
    boot=blocks[rng.integers(len(blocks),size=(NBOOT,len(blocks)))].mean(1)
    return {'delta':float(blocks.mean()),'interval':np.quantile(boot,[.025,.975]).tolist(),'units':len(blocks)}


def calibrated_cost_comparison(path,live,task):
    transitions={}
    for row in live:
        if row['task']!=task: continue
        key=(row['room'],row['target'],row['reset'],row['selected'])
        outcome=(row['visited'],row['after'])
        if key in transitions and transitions[key]!=outcome: raise ValueError('Inconsistent physical replay')
        transitions[key]=outcome
    groups=defaultdict(lambda:defaultdict(list));units=[];errors=[]
    for seed in SEEDS:
        record=json.loads((path/'calibrated_cost'/f'{task}-{seed}.json').read_text())
        units.extend(record['room']);errors.append(max(record['control_max_errors'].values()))
        for method,v in record['methods'].items():
            for key in ('final','early','hit'): groups[method][key].extend(v[key])
            for room,site,reset,goal,p in zip(record['room'],record['site'],record['reset'],record['goals'],v['p']):
                visited,after=transitions[(f'FloorPlan{room}',site,reset,int(p>=.5))]
                groups[method]['success'].append(visited and after==goal)
    means={name:{k:float(np.mean([np.asarray(v)[np.asarray(units)==r].mean() for r in np.unique(units)]))
                   for k,v in metrics.items()} for name,metrics in groups.items()}
    deltas={}
    for a,b in [('dense_new','dense_old'),('terminal_new','terminal_old'),('dense_new','terminal_new'),('dense_new','coverage')]:
        deltas[f'{a} minus {b}']={k:paired(units,groups[a][k],groups[b][k]) for k in groups[a]}
    return {'methods':means,'contrasts':deltas,'control_max_replay_error':max(errors)}


def pusht(path):
    out={}
    for variant in ('v5c','v5b'):
        seeds=[json.loads((path/variant/f'seed_{seed}'/'results.json').read_text()) for seed in SEEDS]
        names=list(seeds[0]['methods'])
        ids=seeds[0]['ids'];family=seeds[0]['family']
        for s in seeds:
            if s['ids']!=ids or s['family']!=family or set(names)!=set(s['methods']):
                raise ValueError('Unmatched methods or episodes in PushT')
        rows={}
        for name in names:
            m=[s['methods'][name] for s in seeds]
            final=np.mean([v['final'] for v in m],axis=0)
            early=np.mean([v['early'] for v in m],axis=0)
            ident=np.mean([v['sibling_correct'] for v in m],axis=0)
            hit=np.stack([v['markers_kept'] for v in m])
            rows[name]={'final':final.mean(1),'h6':final[:,0],'h12':final[:,1],'early':early.mean(1),
                        'mixed':(final.mean(1)+early.mean(1))/2,'marker_hit':(hit>0).mean(0),
                        'two_markers':(hit==2).mean(0),'identify':ident.mean(1)}
            if all('calibrated_early' in v for v in m):
                ce=np.mean([v['calibrated_early'] for v in m],axis=0).mean(1)
                rows[name]['calibrated_early']=ce
                rows[name]['calibrated_mixed']=(final.mean(1)+ce)/2
        deltas={}
        for a,b in [('dense','terminal'),('own_dense','own_terminal'),('gated','dense'),('gated','terminal'),('terminal','released'),
                    ('marker','recent'),('wrong_marker','marker'),('dense','marker'),('dense','best_pair')]:
            if a in rows and b in rows:
                deltas[f'{a} minus {b}']={k:paired(family,rows[a][k],rows[b][k]) for k in rows[a] if k in rows[b]}
        cue_groups=defaultdict(list)
        for seed in seeds:
            terminal,dense=(seed['methods'][k] for k in ('terminal','dense'))
            for i,(a,b) in enumerate(zip(terminal['markers_kept'],dense['markers_kept'])):
                status=('both keep the cue' if a and b else 'only final retains the cue' if a
                        else 'only per-step retains the cue' if b else 'both drop the cue')
                cue_groups[status].append(np.mean(dense['final'][i])-np.mean(terminal['final'][i]))
        gate_counts=[];strata=defaultdict(list)
        for seed in SEEDS:
            audit=json.loads((path/variant/f'seed_{seed}'/'clock_gate.json').read_text())
            gate_counts.append(sum(sum(c['use']) for c in audit['clocks']))
            for s in audit['strata']:
                key=' '.join(map(str,(s['origin'],s['horizon'],s['futures'],s['recent_and_actions'])))
                strata[key].append(s)
        out[variant]={'methods':{name:{k:float(np.mean(v)) for k,v in r.items()} for name,r in rows.items()},
                      'contrasts':deltas,'replay':[s['diagnostics'] for s in seeds],
                      'cue_groups':{name:{'seed_episodes':len(vals),'dense_minus_terminal_final':float(np.mean(vals))}
                                    for name,vals in cue_groups.items()},
                      'enabled_early_clock_horizons':gate_counts,
                      'sibling_strata':{name:{'episode_clocks':v[0]['n'],
                                              'recent_mse':float(np.mean([s['recent_mse'] for s in v])),
                                              'oracle_mse':float(np.mean([s['oracle_mse'] for s in v]))} for name,v in strata.items()},
                      'episodes':len(ids),'families':len(set(family)),'seeds':SEEDS,
                      'matched_training':[s.get('matched_training') for s in seeds],
                      'forecast_counts':{k:seeds[0].get(k) for k in ('table_forecasts_train','final_pair_forecasts_train')},
                      'final_by_seed':{name:[float(np.mean(s['methods'][name]['final'])) for s in seeds] for name in names}}
    return out


def household(path):
    inventory=json.loads((path/'rooms.json').read_text())
    view_audit=json.loads((path/'view_audit.json').read_text())
    live=json.loads((path/'deployment.json').read_text())
    online=json.loads((path/'online.json').read_text())
    matched={(r['task'],r['seed'],r['episode'],r['method']):r for r in live}
    if len(matched)!=len(live): raise ValueError('Duplicate physical trial')
    out={}
    for task in ('open','switch'):
        records=[json.loads((path/f'{task}-{s}.json').read_text()) for s in SEEDS]
        by=defaultdict(list)
        for record in records:
            for r in record['rows']:
                key=(task,r['seed'],r['episode'],r['method'])
                e=matched.pop(key)
                if e['target']!=r['target'] or e['room']!='FloorPlan'+str(r['room']): raise ValueError('Mismatched live trial')
                by[r['method']].append((r,e))
        rows={};units={};change={};goals={}
        for name,vals in by.items():
            vals=sorted(vals,key=lambda v:(v[0]['room'],v[0]['seed'],v[0]['episode']))
            units[name]=[v[0]['room'] for v in vals]
            rows[name]={k:np.asarray([v[0][k] for v in vals]) for k in ('final','early','hit','correct')}
            for k in ('success','command_ok','visited'):
                rows[name][k]=np.asarray([v[1][k] for v in vals])
            change[name]=np.asarray([v[1]['reset']!=v[1]['goal'] for v in vals])
            goals[name]=np.asarray([v[1]['goal'] for v in vals])
        deltas={}
        for a,b in [('dense','terminal'),('own_dense','own_terminal'),('dense','coverage'),
                    ('oracle_cue','recent'),('wrong_cue','oracle_cue'),('full','recent'),
                    ('calibrated_cue','oracle_cue'),('dense_calibrated','dense'),('site_summary','dense'),('site_summary','full')]:
            if units[a]!=units[b]: raise ValueError('Room pairing mismatch')
            deltas[f'{a} minus {b}']={k:paired(units[a],rows[a][k],rows[b][k]) for k in rows[a]}
        means={}
        for name,d in rows.items():
            u=np.array(units[name]);active=change[name]
            means[name]={k:float(np.mean([v[u==r].mean() for r in np.unique(u)])) for k,v in d.items()}
            means[name]['changed_success']=float(np.mean([d['success'][(u==r)&active].mean() for r in np.unique(u)]))
            for bit in (0,1):
                means[name][f'hit_when_goal_{bit}']=float(np.mean([d['hit'][(u==r)&(goals[name]==bit)].mean() for r in np.unique(u)]))
            for label,group in [('when_kept',d['hit']),('when_missing',~d['hit'])]:
                values=[d['success'][(u==r)&group].mean() for r in np.unique(u) if np.any((u==r)&group)]
                means[name]['success_'+label]=float(np.mean(values)) if values else None
        transitions={(v['room'],v['target'],v['reset'],v['selected']) for v in live if v['task']==task}
        running=[v for v in online if v['task']==task]
        live_room=[v['room'] for v in running]
        if len({(v['room'],v['seed'],v['stream'],v['world']) for v in running})!=len(running):
            raise ValueError('Online adaptation received a repeated hidden world within a stream')
        same_action=[r for r in running if r['actor']==r['fixed_actor']]
        online_summary={'trials':len(running),'room_count':len(set(live_room)),
                        'changed_action_rate':1-len(same_action)/len(running),
                        'same_action_trials':len(same_action),
                        'same_action_outcome_disagreements':sum(r['live_success']!=r['fixed_success'] for r in same_action),
                        'mean_reader_updates_per_eight_trials':sum(r['has_view'] and r['command_ok'] for r in running)/
                            len({(r['room'],r['seed'],r['stream']) for r in running})}
        for a,b in [('live_success','fixed_success'),('brier','fixed_brier')]:
            aa=np.array([v[a] for v in running]);bb=np.array([v[b] for v in running])
            online_summary[a]=float(np.mean(aa));online_summary[b]=float(np.mean(bb))
            online_summary[a+'_delta']=paired(live_room,aa,bb)
            later=np.array([v['step']>=4 for v in running])
            online_summary[a+'_last_four_delta']=paired(np.asarray(live_room)[later],aa[later],bb[later])
        perception={}
        for split in ('train','validation'):
            probes=[r for r in view_audit if r['task']==task and r['split']==split]
            counts={r['room'] for r in probes}
            perception[split]={k:float(np.mean([np.mean([r[k] for r in probes if r['room']==n]) for n in counts]))
                               for k in ('pixel_identical','mean_absolute_rgb','correct_order','both_correct')}
            perception[split]['matched_pose_pairs_per_seed']=sum(r['seed']==SEEDS[0] for r in probes)
        out[task]={'methods':means,'contrasts':deltas,'perception':perception,'train_rooms':records[0]['train_rooms'],
                   'validation_rooms':records[0]['val_rooms'],'episodes':records[0]['n_val'],'train_episodes':records[0]['n_train'],
                   'excluded_rooms':{k:v['excluded'] for k,v in inventory[task].items() if 'excluded' in v},
                   'capture_renderers':sorted({v['capture']['renderer'] for v in inventory[task].values() if 'capture' in v}),
                   'transitions_executed':len(transitions),'actuator_commands':sum(reset!=cmd for _,_,reset,cmd in transitions),
                   'online':online_summary,'seeds':SEEDS}
        if all((path/'calibrated_cost'/f'{task}-{seed}.json').is_file() for seed in SEEDS):
            out[task]['calibrated_cost']=calibrated_cost_comparison(path,live,task)
    if matched: raise ValueError('Unmatched deployments')
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',choices=('pusht','room'))
    args=ap.parse_args()
    path=ROOT/'runs'/('pusht_feedback_20261211' if args.study=='pusht' else 'room_feedback_20261211')
    result=pusht(path) if args.study=='pusht' else household(path)
    dest=path/'summary.json';dest.write_text(json.dumps(result,indent=2)+'\n')
    for tag,x in result.items():
        for name,s in x['methods'].items(): print(tag,name,{k:round(v,4) for k,v in s.items() if v is not None})
        for name in ('dense minus terminal','own_dense minus own_terminal'):
            if name in x['contrasts']: print(tag,name,x['contrasts'][name]['final'])


if __name__=='__main__':
    main()
