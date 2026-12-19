"""Paired F1 and E3 screen for a puck with a late two-dimensional goal."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next as env

OUT, BUILD, L = env.OUT, env.BUILD, env.L
OPTIONS = list(product((.5, 1., None), (False, True), (0, 1), (.125, .5, 1.3)))
SURVIVE = np.array([[1,2],[0,2],[0,1]])
SEEDS = 17, 29, 43


def receipt():
    files = [Path(__file__), OUT/'scoring.md', OUT/'train.json', Path(env.__file__)]
    return {str(p.relative_to(L.ROOT)):L.sha(p) for p in files}


def data(split):
    bank = env.load(split)
    history = bank['history']
    tr = bank['traces']
    n = len(history)
    assert tr.shape[:2] == (n,9)
    assert np.all(tr[:, :, :, :4] == tr[:, :1, :, :4])
    assert np.all(np.diff(np.sort(bank['ids'],axis=1),axis=1)>0)
    surfaces = bank['fields'].reshape(n,3,3,2,2)
    assert np.all(surfaces[:,:,:,0] == surfaces[:,:,:1,0])
    assert np.all(surfaces[:,:,:,1] == surfaces[:,:1,:,1])
    pos = tr[...,3:6]
    over = (np.abs(pos[...,:2] - bank['table'][:,None,None,None,:2]) > bank['half'][:,None,None,None,:2]).any(-1)
    bad = (over | (pos[...,2] < .39)).any(-1)
    displacement = pos[..., -1, :] - history[:,None,None,-1,3:]
    distance = np.linalg.norm(displacement[:,:,:16,None]-env.TARGETS,axis=-1)
    y = (distance < .05) & ~bad[:,:,:16,None]
    assert displacement[:,:,16:,0].min() > 0
    geo = history[:,-1,3:5]-history[:,-1,:2]
    return dict(seed=bank['seed'], geometry=1000*geo, ids=bank['ids'], probes=displacement[:,:,16:],
                y=y, bad=bad, distance=distance)


def subset(data,mask):
    return {k:v[mask] for k,v in data.items()}


def readings(train, test):
    order = train['ids'].argsort(1)
    sorted_obs = np.take_along_axis(train['probes'],order[:,None,:,None],2)
    thresholds = np.quantile(sorted_obs[...,0].reshape(-1,16),np.arange(1,8)/8,axis=0)
    def bins(observations, edges):
        return 2*(observations[None,...,0]>=edges).sum(0) + (observations[...,1]>=0)
    profile = bins(sorted_obs, thresholds[:,None,None,:]).reshape(-1,16)
    ids, obs = test['ids'][:,:8], test['probes'][:,:,:8]
    xt = bins(obs, thresholds[:,ids][:,:,None,:])
    return profile, (xt+ids[:,None,:]*16).reshape(-1,8).astype(np.uint8)


def geometry(rows):
    return np.repeat(rows['geometry'],9,axis=0)


def responses(rows):
    return rows['y'].reshape(-1,16,8)


def posterior(cost):
    w = np.exp(-(cost-cost.min(1,keepdims=True)))
    return w/w.sum(1,keepdims=True)


class Decoder:
    def __init__(self, profile, train, options):
        self.sigma, self.split, sign, self.alpha = options
        self.geometry = geometry(train)
        y = responses(train)
        self.y = [y[:,i:i+8].reshape(len(y),-1).astype(float) for i in (0,8)]
        ids = np.arange(256)[:,None]
        from_profile = profile[:,ids[:,0]//16].T
        self.error = ((from_profile//2-(ids%16)//2)**2 + sign*(from_profile%2 != ids%2)).astype(np.int16)
        self.calls = 0

    def values(self, errors, geometry=None):
        self.calls += len(errors)
        geo = 0
        if geometry is not None and self.sigma is not None:
            geo = .5*(((geometry[:,None]-self.geometry[None])/self.sigma)**2).sum(2)
        if self.split:
            weights = [posterior(geo + self.alpha*part) for part in errors.transpose(1,0,2)]
        else:
            weights = [posterior(geo + self.alpha*errors.sum(1))]*2
        return np.concatenate([w@y for w,y in zip(weights,self.y)],axis=1).reshape(len(errors),16,8)

    def predict(self,tokens,geometry=None):
        cost = self.error[tokens]
        by_side = np.stack([(cost*(tokens[:,:,None]//128 == side)).sum(1) for side in range(2)],axis=1)
        return self.values(by_side,geometry)


def achieved(y, actions):
    return np.take_along_axis(y, actions[:,None,:], axis=1)[:,0]


def fit():
    start = perf_counter()
    source = data('train')
    grid = np.zeros((4,len(OPTIONS),3))
    for fold in range(4):
        validation = source['seed']%4==fold
        train,test = subset(source,~validation),subset(source,validation)
        profile, x = readings(train,test)
        truth, geo = responses(test), geometry(test)
        for i,params in enumerate(OPTIONS):
            model = Decoder(profile,train,params)
            for j, length in enumerate((2,8,0)):
                actions = model.predict(x[:,:length],geo).argmax(1)
                grid[fold,i,j] = achieved(truth,actions).mean()
    selected = OPTIONS[grid[:,:,:2].mean((0,2)).argmax()]
    recent = OPTIONS[grid[:,:,2].mean(0).argmax()]
    record = dict(inputs=receipt(), options=OPTIONS, scores=grid.tolist(), selected=selected,
                  recent=recent, seconds=perf_counter()-start)
    with (OUT/'fit.json').open('x') as f:
        json.dump(record,f)
    print(selected, grid[:,:,:2].mean((0,2)).max(), recent, grid[:,:,2].mean(0).max())


def project(model,tokens,early=False):
    x = tokens.repeat(8 if early else 1,axis=0)
    mem, rows = x[:,:2], np.arange(len(x))
    for token in x[:,2:].T:
        pool = np.column_stack([mem,token])
        candidates = pool[:,SURVIVE]
        truth = model.predict(pool)
        acts = model.predict(candidates.reshape(-1,2)).argmax(1).reshape(len(rows),3,8)
        scores = np.take_along_axis(truth,acts,1)
        values = scores[rows,:,rows%8] if early else scores.mean(-1)
        mem = candidates[rows,values.argmax(1)]
    return mem


def nominate(tokens,key,split):
    mem = tokens[:,:2]
    for incoming in tokens[:,2:].T:
        pool = np.column_stack([mem,incoming])
        index = np.argsort(-key[pool],axis=1,kind='stable')
        if split:
            rank = np.take_along_axis(pool,index,axis=1)//128
            replace = (rank[:,0]==rank[:,1]) & (rank[:,0]!=rank[:,2])
            index[replace,1] = index[replace,2]
        mem = np.take_along_axis(pool,np.sort(index[:,:2],axis=1),axis=1)
    return mem


def coverage(tokens,single):
    rows = np.arange(len(tokens))
    mem = tokens[:,:2]
    for incoming in tokens[:,2:].T:
        pairs = np.column_stack([mem,incoming])[:,SURVIVE]
        scores = single[pairs].max(2).mean(2)
        mem = pairs[rows,scores.argmax(1)]
    return mem


def reservoir(x):
    rng = np.random.default_rng(191210)
    mem = x[:,:2].copy()
    for k in range(2,x.shape[1]):
        draw = rng.integers(k+1,size=len(x))
        idx = np.flatnonzero(draw<2)
        mem[idx,draw[idx]] = x[idx,k]
    return mem


class Belief:
    def __init__(self,model,profile):
        rng = np.random.default_rng(17)
        self.model = model
        self.code = np.zeros((2,256,len(profile)),np.int16)
        for i,block in enumerate(self.code):
            block[1:129] = model.error[128*i:128*(i+1)]
            probe = rng.integers(0,len(profile),127)
            size = rng.integers(2,9,127)
            order = rng.random((127,8)).argsort(1)+8*i
            obs = order*16 + profile[probe[:,None],order]
            for j in range(8):
                block[129:] += model.error[obs[:,j]]*(j<size[:,None])
        self.roots = np.stack([np.sqrt(posterior(block*self.model.alpha)) for block in self.code])

    def step(self,state,token):
        result = state.copy()
        for lane in (0,1):
            ids = np.flatnonzero(token//128==lane)
            if len(ids):
                v = self.code[lane,state[ids,lane]] + self.model.error[token[ids]]
                root = np.sqrt(posterior(self.model.alpha*v))
                result[ids,lane] = (root@self.roots[lane].T).argmax(1)
        return result

    def encode(self,x):
        state = np.zeros((len(x),2),np.uint8)
        for t in x.T:
            state = self.step(state,t)
        return state

    def predict(self,state,geo):
        return self.model.values(self.code[np.arange(2)[None,:],state],geo)


def bootstrap(scores):
    n = len(next(iter(scores.values())))
    draws = np.random.default_rng(191223).integers(0,n,size=(20000,n))
    out = {}
    for key,value in scores.items():
        assert value.shape==(n,)
        lo,hi = np.percentile(value[draws].mean(1),[2.5,97.5])
        out[key] = dict(mean=value.mean(),ci=[lo,hi],families=value.tolist())
    return out


def family(v):
    return v.reshape(32,-1).mean(1)


def field_swaps(y, actions):
    act = actions.reshape(-1,3,3,8)
    result = {}
    for key,own in [('requested',True), ('opposite',False)]:
        averaged = []
        for j in range(3):
            donated = act.copy()
            for side in (0,1):
                axis = 1+side if own else 2-side
                donated[...,side::2] = np.roll(act[...,side::2],j,axis=axis)
            averaged.append(family(achieved(y,donated.reshape(-1,8))))
        result[key] = averaged[0]-np.mean(averaged,axis=0)
    return result


def rates(s):
    return {k:round(100*v.mean(),2) for k,v in s.items()}


def evaluate():
    start = perf_counter()
    fit = json.loads((OUT/'fit.json').read_text())
    assert fit['inputs']==receipt()
    train,test = data('train'),data('dev')
    assert not np.intersect1d(train['seed'],test['seed']).size
    profile,x = readings(train,test)
    geo, y = geometry(test), responses(test)
    model = Decoder(profile,train,fit['selected'])
    truth = test['y']
    optimal = truth.any(2)
    values = dict(state=family(optimal), common=truth.mean(1).max(1).mean(1))
    shared = (truth==optimal[:,:,None,:]).all(1).any(1)
    values['no_common'] = (~shared).mean(1)
    values['physics_gain'] = values['state']-values['common']
    assert np.allclose(truth.mean(1).max(1),optimal.mean(1)) == bool(shared.all())
    logs, simple = {}, []
    def evaluate_memory(key,write,control=True,decoder=model,prior=False,early=False,belief=None):
        called, t = decoder.calls, perf_counter()
        memory = write()
        if belief is None:
            prob = decoder.predict(memory,None if prior else geo.repeat(8,0) if early else geo)
        else:
            prob = belief.predict(memory,geo)
        acts = prob.argmax(1)
        if early:
            acts = acts.reshape(-1,8,8).diagonal(axis1=1,axis2=2)
        seconds = perf_counter()-t
        values[key] = family(achieved(y,acts))
        address = acts.reshape(-1,9,8)
        idx = (np.arange(32)[:,None,None],np.arange(9)[None,:,None],address)
        effort = (env.commands(env.DELIVERY)**2).sum((1,2))
        logs[key] = dict(memory=memory.tolist(),actions=acts.tolist(),calls=(decoder.calls-called)/len(memory),
                         bytes=memory.nbytes//len(memory),seconds=seconds, violations=int(test['bad'][idx].sum()),
                         error_mm=1000*test['distance'][(*idx,np.arange(8))].mean(),effort=effort[acts].mean())
        if control:
            simple.append(key)
        if key in ('full','causal','belief','recent','side_fastest','side_middle'):
            swaps = field_swaps(y,acts)
            for k,v in swaps.items():
                values[key+'_swap_'+k] = v
            values[key+'_specific'] = swaps['requested'] - swaps['opposite']
    evaluate_memory('prior',lambda:x[:,:0],prior=True)
    evaluate_memory('recent',lambda:x[:,:0])
    evaluate_memory('reactive',lambda:x[:,:0],decoder=Decoder(profile,train,fit['recent']))
    evaluate_memory('full',lambda:x,False)
    print('F1',rates(values),flush=True)
    evaluate_memory('causal',lambda:project(model,x),False)
    evaluate_memory('early',lambda:project(model,x,True),False,early=True)
    for key,mem in [('fifo',x[:,-2:]),('first',x[:,:2]),('coverage',x[:,[0,-1]]),('random',reservoir(x))]:
        evaluate_memory(key,lambda:mem)
    universe = np.arange(256)
    speed = env.PROBES[(universe//16)%8]
    prior = model.predict(np.zeros((1,0),np.uint8)).max(1)
    gain = model.predict(universe[:,None]).max(1)-prior
    for key,score in [('first',np.zeros(256)),('fastest',speed),('middle',-np.abs(speed-.65)),
                      ('octile',(universe%16)//2),('gain',gain.mean(1))]:
        for split in [False,True]:
            if not split and key=='first':
                continue
            evaluate_memory(('side_' if split else '')+key,lambda:nominate(x,score,split))
    evaluate_memory('goal_cover',lambda:coverage(x,gain))
    b = Belief(model,profile)
    evaluate_memory('belief',lambda:b.encode(x),belief=b)
    obs = []
    for n in (0,1,2):
        for subset_ids in combinations(range(8),n):
            actions = model.predict(x[:,subset_ids],geo).argmax(1)
            obs.append(achieved(y,actions))
    achieved_pairs = np.stack(obs,axis=1)
    values['best_subset'] = family(achieved_pairs.mean(2).max(1))
    values['best_per_goal'] = family(achieved_pairs.max(1))
    for key in ('causal','fifo','side_fastest','side_gain','side_middle'):
        assert np.all(values[key]<=values['best_subset']+1e-12)
    best = max(simple,key=lambda k:values[k].mean())
    base = max(('recent','reactive','prior'),key=lambda k:values[k].mean())
    values['history_gain'] = values['full']-values[base]
    values['causal_gain'] = values['causal']-values[base]
    values['causal_vs_common'] = values['causal']-values['common']
    values['full_vs_common'] = values['full']-values['common']
    values['recovery_margin'] = values['causal_gain']-.7*values['history_gain']
    values['early_gain'] = values['early']-values['causal']
    values['lead'] = values['causal']-values[best]
    values['upper_gap'] = values['best_subset']-values[best]
    values['state_gap'] = values['state']-values[best]
    for k in simple:
        values['causal_vs_'+k] = values['causal']-values[k]
    result = dict(logs=logs,scores=bootstrap(values),eligible=simple,best=best,baseline=base,
                  recovery=values['causal_gain'].mean()/values['history_gain'].mean(),
                  calibration_violations=int(test['bad'][:,:,16:].sum()),delivery_violations=int(test['bad'][:,:,:16].sum()),
                  belief_bytes=b.code.nbytes+b.roots.nbytes,fit=L.sha(OUT/'fit.json'),
                  bank=L.sha(OUT/'dev.json'),source=L.sha(__file__),seconds=perf_counter()-start)
    with (OUT/'scores.json').open('x') as fh:
        json.dump(result,fh,allow_nan=False)
    print('E3',best,base,rates(values),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=('fit','evaluate'))
    args = p.parse_args()
    fit() if args.stage=='fit' else evaluate()
