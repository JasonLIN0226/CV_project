"""E4 sensitivity, cross-physics transfer and the relevance of the nonrequested side."""

import json
from itertools import combinations
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_diagonal as D
from scripts.evaluate import slide_next_score as S
from scripts.evaluate import physical_fetch_gru as G

OUT,E,L = D.OUT,D.E,D.L


def data(split):
    source = D.load(split)
    tr = source['traces']
    history = source['history']
    positions = tr[...,3:6]
    ended = positions[..., -1,:]-history[:,None,None,-1,3:6]
    distance = np.linalg.norm(ended[:,:,:16,None]-E.TARGETS,axis=-1)
    off = np.abs(positions[...,:2]-source['table'][:,None,None,None,:2])>source['half'][:,None,None,None,:2]
    bad = (off.any(-1)|(positions[...,2]<.39)).any(-1)
    success = (distance<.05)&~bad[:,:,:16,None]
    assert np.all(ended[:,:,16:,0]>0)
    return dict(seed=source['seed'],geometry=1000*(history[:,-1,3:5]-history[:,-1,:2]),
                ids=source['ids'],probes=ended[:,:,16:],y=success,bad=bad,distance=distance)


def calibrate(src):
    counts = np.zeros((4,len(S.OPTIONS),3))
    for fold in range(4):
        test = src['seed']%4==fold
        train,hold = S.subset(src,~test),S.subset(src,test)
        profile,x = S.readings(train,hold)
        for k,opt in enumerate(S.OPTIONS):
            decoder = S.Decoder(profile,train,opt)
            for i,t in enumerate((2,8,0)):
                picks = decoder.predict(x[:,:t],S.geometry(hold)).argmax(1)
                counts[fold,k,i] = S.achieved(S.responses(hold),picks).mean()
    return dict(selected=S.OPTIONS[counts[:,:,:2].mean((0,2)).argmax()],
                recent=S.OPTIONS[counts[:,:,2].mean(0).argmax()],cv=counts.tolist())


def influences(y,actions):
    joint = y.reshape(32,3,3,16,8)
    a = actions.reshape(32,3,3,8)
    result = {}
    for kind in ('requested','opposite'):
        affected, changed = [],[]
        for side in range(2):
            axis = (1+side) if kind=='requested' else 2-side
            flips = joint[...,side::2].max(axis)-joint[...,side::2].min(axis)
            affected.append(flips.reshape(32,-1).mean(1))
            current = a[...,side::2]
            disagreement = [np.mean(current!=np.roll(current,j,axis),axis=(1,2,3)) for j in (1,2)]
            changed.append(np.mean(disagreement,axis=0))
        result[kind+'_sensitivity'] = np.mean(affected,axis=0)
        result[kind+'_changed'] = np.mean(changed,axis=0)
    return result


def screen(train,test,cfg,full=True):
    start = perf_counter()
    profile,x = S.readings(train,test)
    model = S.Decoder(profile,train,cfg['selected'])
    geo,y = S.geometry(test), S.responses(test)
    truth = test['y']
    optimal = truth.any(2)
    values = dict(state=S.family(optimal),common=truth.mean(1).max(1).mean(1))
    values['physics_gain'] = values['state']-values['common']
    values['no_common'] = (truth.sum(1).max(1)<optimal.sum(1)).mean(1)
    logs,controls = {},[]
    def record(key,memory,actions,simple=True):
        if simple:
            controls.append(key)
        masks = S.achieved(y,actions)
        values[key] = S.family(masks)
        idx = np.arange(32)[:,None,None],np.arange(9)[None,:,None],actions.reshape(32,9,8)
        effort = np.square(E.commands(E.DELIVERY)).sum((1,2))
        logs[key] = dict(memory=memory.tolist(),actions=actions.tolist(),bytes=memory.nbytes//len(memory),
                         mean_error_mm=1000*test['distance'][(*idx,np.arange(8))].mean(),
                         violations=int(test['bad'][idx].sum()),effort=effort[actions].mean())
        if key in ('causal','full','belief','side_middle','recent'):
            swaps = S.field_swaps(y,actions)
            for k,delta in swaps.items():
                values[key+'_swap_'+k] = delta
            values[key+'_specific'] = swaps['requested']-swaps['opposite']
            for k,delta in influences(y.astype(int),actions).items():
                values[key+'_'+k] = delta
    def save(key,mem,simple=True):
        record(key,mem,model.predict(mem,geo).argmax(1),simple)
    record('prior',x[:,:0],model.predict(x[:,:0]).argmax(1))
    save('recent',x[:,:0])
    choices = S.Decoder(profile,train,cfg['recent']).predict(x[:,:0],geo).argmax(1)
    record('reactive',x[:,:0],choices)
    save('full',x,False)
    save('causal',S.project(model,x),False)
    keys = np.arange(256)
    speed = E.PROBES[(keys//16)%8]
    save('side_middle',S.nominate(x,-np.abs(speed-.65),True))
    belief = S.Belief(model,profile)
    memory = belief.encode(x)
    record('belief',memory,belief.predict(memory,geo).argmax(1))
    if full:
        mem = S.project(model,x,True)
        choices = model.predict(mem,geo.repeat(8,axis=0)).argmax(1).reshape(-1,8,8).diagonal(axis1=1,axis2=2)
        record('early',mem,choices,False)
        for key,mem in [('fifo',x[:,-2:]),('first',x[:,:2]),('random',S.reservoir(x)),('coverage',x[:,[0,-1]])]:
            save(key,mem)
        gain = model.predict(keys[:,None]).max(1)-model.predict(x[:1,:0]).max(1)
        for key,rank in [('first',np.zeros(256)),('fastest',speed),('middle',-np.abs(speed-.65)),
                         ('octile',(keys%16)//2),('gain',gain.mean(1))]:
            for side in [False,True]:
                label = ('side_' if side else '')+key
                if label not in logs:
                    save(label,S.nominate(x,rank,side))
        save('goal_cover',S.coverage(x,gain))
        obs = []
        for length in (0,1,2):
            for ids in combinations(range(8),length):
                pred = model.predict(x[:,ids],geo)
                obs.append(S.achieved(y,pred.argmax(1)))
        outcomes = np.stack(obs,axis=1)
        values['best_subset'] = S.family(outcomes.mean(2).max(1))
        values['best_per_goal'] = S.family(outcomes.max(1))
        assert np.all(values['causal']<=values['best_subset']+1e-12)
        _,train_x = S.readings(train,train)
        for seed in S.SEEDS:
            stats = G.fit(train_x,S.responses(train),x,seed,60)
            key = f'gru_{seed}'
            record(key,stats.pop('state'),stats.pop('decisions'),False)
            stats.pop('scores')
            logs[key]['timing'] = stats
        controls.append('gru')
        values['gru'] = np.mean([values[f'gru_{seed}'] for seed in S.SEEDS],axis=0)
    best = max(controls,key=lambda k:values[k].mean())
    base = max(('prior','recent','reactive'),key=lambda k:values[k].mean())
    values['lead'] = values['causal']-values[best]
    values['history_gain'] = values['full']-values[base]
    values['causal_gain'] = values['causal']-values[base]
    values['causal_vs_common'] = values['causal']-values['common']
    values['recovery_margin'] = values['causal_gain']-.70*values['history_gain']
    if full:
        values['upper_gap'] = values['best_subset']-values[best]
        values['early_gain'] = values['early']-values['causal']
        values['state_gap'] = values['state']-values[best]
    for k in controls:
        values['causal_vs_'+k] = values['causal']-values[k]
    print('recalibrated' if full else 'frozen',best,base,S.rates(values),flush=True)
    return dict(best=best,baseline=base,scores=S.bootstrap(values),logs=logs,cfg=cfg,elapsed=perf_counter()-start,
                cal_violations=int(test['bad'][:,:,16:].sum()),delivery_violations=int(test['bad'][:,:,:16].sum()),
                recovery=values['causal_gain'].mean()/values['history_gain'].mean())


def main():
    G.torch.set_num_threads(1)
    start = perf_counter()
    train = data('train')
    fixed = S.data('train')
    fit = json.loads((OUT/'fit.json').read_text())
    cfg = calibrate(train)
    print(cfg['selected'],cfg['recent'],flush=True)
    test = data('dev')
    previous = json.loads((OUT/'scores.json').read_text())
    original = S.data('dev')
    raw = previous['scores']
    for k in ('causal','full','side_middle','belief','recent'):
        actions = np.array(previous['logs'][k]['actions'])
        observed = influences(S.responses(original).astype(int),actions)
        raw.update(S.bootstrap({k+'_'+key:v for key,v in observed.items()}))
    print('straight', {k:round(100*v['mean'],3) for k,v in raw.items() if k.startswith('causal_')},flush=True)
    a = screen(fixed,test,fit,False)
    b = screen(train,test,cfg)
    def differences(first,second):
        return S.bootstrap({k:np.subtract(v['families'],second[k]['families']) for k,v in first.items() if k in second})
    files = [__file__,S.__file__,D.__file__,G.__file__,OUT/'fit.json',OUT/'scores.json',OUT/'diagonal_train.json',
             OUT/'diagonal_dev.json',OUT/'diagonal.md']
    report = dict(original=raw,frozen=a,recalibrated=b,shift=differences(a['scores'],raw),
                  retraining=differences(b['scores'],a['scores']),total=differences(b['scores'],raw),
                  inputs={str(k):L.sha(k) for k in files},seconds=perf_counter()-start)
    with (OUT/'diagonal_scores.json').open('x') as f:
        json.dump(report,f,allow_nan=False)


if __name__=='__main__':
    main()
