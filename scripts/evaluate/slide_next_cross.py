"""Factorial intervention on the forecast used to select evidence and to act on it."""

import json
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_follow as F

S,L,OUT = F.S,F.L,F.OUT


def study(train,dev,archive,native):
    profile,x = S.readings(train,dev)
    geo,y = S.geometry(dev),S.responses(dev)
    models = {name:S.Decoder(profile,train,(1.,name=='split',0,.5)) for name in ('split','joint')}
    mem = {key:S.project(m,x) for key,m in models.items()}
    np.testing.assert_array_equal(mem[native],archive['logs']['causal']['memory'])
    raws = {}
    logs = {}
    choices = {}
    for key in ('full','side_middle','goal_cover'):
        mem[key] = np.array(archive['logs'][key]['memory'],np.uint8)
    for writer,history in mem.items():
        raws['both_'+writer] = S.family((history//128).min(1)!=(history//128).max(1))
        for reader,model in models.items():
            k = writer+'_'+reader
            policy = model.predict(history,geo).argmax(1)
            choices[k] = policy
            raws[k] = S.family(S.achieved(y,policy))
            logs[k] = policy.tolist()
            if reader==native and (writer==native or writer not in models):
                source = writer if writer not in models else 'causal'
                np.testing.assert_array_equal(policy,archive['logs'][source]['actions'])
    for label, first,second in (('write_under_split','joint_split','split_split'),
                                ('write_under_joint','joint_joint','split_joint'),
                                ('read_under_split','split_joint','split_split'),
                                ('read_under_joint','joint_joint','joint_split'),
                                ('effect','joint_joint','split_split')):
        raws[label] = raws[first]-raws[second]
        raws[label+'_changes'] = S.family(choices[first]!=choices[second])
    raws['interaction'] = raws['read_under_joint']-raws['read_under_split']
    raws['memory_diff'] = S.family((mem['joint']!=mem['split']).any(1))
    raws['both_diff'] = raws['both_joint']-raws['both_split']
    for key in ('full','side_middle','goal_cover'):
        raws[key+'_read_gain'] = raws[key+'_joint']-raws[key+'_split']
    stats = S.bootstrap(raws)
    for k in ('split_split','split_joint','joint_split','joint_joint','write_under_split','write_under_joint',
              'read_under_split','read_under_joint','effect','interaction','memory_diff','both_split','both_joint',
              'full_read_gain','side_middle_read_gain','goal_cover_read_gain'):
        s = stats[k]
        print(k,np.round(np.array([s['mean'],*s['ci']])*100,2))
    return dict(stats=stats,choices=logs,memory={k:v.tolist() for k,v in mem.items()})


def main():
    start = perf_counter()
    original = json.loads((OUT/'scores.json').read_text())
    diag = json.loads((OUT/'diagonal_scores.json').read_text())
    straight = study(S.data('train'),S.data('dev'),original,'split')
    tilted = study(F.data('train'),F.data('dev'),diag['recalibrated'],'joint')
    entry = {k: np.subtract(v['families'],straight['stats'][k]['families']) for k,v in tilted['stats'].items()}
    src = [OUT/'scores.json',OUT/'diagonal_scores.json',OUT/'cross.md',__file__]
    report = dict(straight=straight, tilted=tilted, differences=S.bootstrap(entry),
                  sources={str(k):L.sha(k) for k in src},seconds=perf_counter()-start)
    with (OUT/'cross.json').open('x') as f:
        json.dump(report,f,allow_nan=False)


if __name__=='__main__':
    main()
