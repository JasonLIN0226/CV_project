"""Training-only replay of independently replaced sliding surfaces in FetchSlide."""

import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_follow as F
from scripts.evaluate import slide_next_score as S

OUT = S.L.ROOT/'runs/slide_change_20261214'
CALENDARS = dict(static=(0,0), left=(0,1), right=(0,2), left_then_right=(1,2),
                 right_then_left=(2,1), both_late=(0,3))
PHASE = np.array([0,0,0,1,1,1,2,2],np.uint8)
CONTROLS = ('recent','fifo','first','bookends','reservoir','middle','coverage','filter')
ROLLS = 9*9
GOALS = 8


def paths(calendar):
    old,final = np.indices((9,9)).reshape(2,-1)
    states = []
    for phase in range(3):
        future = sum(calendar[phase:])
        a = (old if future&1 else final)//3
        b = (old if future&2 else final)%3
        states.append(a*3+b)
    assert np.array_equal(states[-1],final)
    return np.stack(states,axis=1)


def stream(encoded,calendar):
    ix = paths(calendar)[:,PHASE]
    observed = encoded[:,ix,np.arange(8)[None,:]]
    return observed.reshape(-1,8)


def tokens(train,test):
    ids = train['ids'].argsort(1)
    raw = np.take_along_axis(train['probes'][...,0],ids[:,None,:],2)
    edges = np.quantile(raw.reshape(-1,16),[.25,.5,.75],axis=0)
    profile = (raw[None]>=edges[:,None,None,:]).sum(0)
    commands = test['ids'][:,:8]
    reading = (test['probes'][None,:,:,:8,0]>=edges[:,commands][:,:,None,:]).sum(0)
    x = (64*PHASE+4*commands[:,None,:]+reading).astype(np.uint8)
    np.testing.assert_array_equal(x//64,np.broadcast_to(PHASE,x.shape))
    np.testing.assert_array_equal((x%64)//4,np.broadcast_to(commands[:,None,:],x.shape))
    return profile,x


def reset(weight,event):
    for lane in (0,1):
        if event&(1<<lane):
            mean = weight.mean(axis=2+lane,keepdims=True)
            weight = np.broadcast_to(mean,weight.shape)
    return weight


def normalize(a):
    return a/a.sum(axis=1,keepdims=True)


class Forecast:
    def __init__(self,train,profile,calendar):
        self.calendar = calendar
        self.n = len(profile)
        self.geo = train['geometry']
        self.y = train['y'].reshape(-1,128).astype(float)
        code = np.arange(64)
        error = profile[...,code//4]-code%4
        self.likelihood = np.exp(-2*np.moveaxis(error,-1,0).reshape(64,self.n,3,3)**2)
        self.calls = 0

    def posterior(self,x):
        w = np.ones((len(x),self.n,3,3))
        for phase in range(3):
            for column in x.T:
                idx = np.flatnonzero(column//64==phase)
                if len(idx):
                    w[idx] *= self.likelihood[column[idx]%64]
            if phase<2 and self.calendar[phase]:
                w = reset(w,self.calendar[phase]).copy()
        return w

    def predict(self,w,geo):
        self.calls += len(w)
        if geo is not None:
            dist = .5*np.square(geo[:,None]-self.geo[None]).sum(2)
            w = w * np.exp(dist.min(1,keepdims=True)-dist)[:,:,None,None]
        return (normalize(w.reshape(len(w),-1))@self.y).reshape(-1,16,8)

    def query(self,x,geo=None):
        if geo is None and len(x)>200:
            unique,index = np.unique(x,axis=0,return_inverse=True)
            return self.predict(self.posterior(unique),None)[index.reshape(-1)]
        return self.predict(self.posterior(x),geo)


def project(model,x):
    kept = x[:,:2]
    rows = np.arange(len(x))
    for incoming in x[:,2:].T:
        pool = np.column_stack((kept,incoming))
        options = pool[:,S.SURVIVE]
        actions = model.query(options.reshape(-1,2)).argmax(1).reshape(-1,3,8)
        score = np.take_along_axis(model.query(pool),actions,axis=1).mean(2)
        kept = options[rows,score.argmax(1)]
    return kept


def middle(x):
    kept = x[:,:2]
    rows = np.arange(len(x))
    for incoming in x[:,2:].T:
        options = np.column_stack((kept,incoming))[:,S.SURVIVE]
        commands = (options%64)//4
        speed = S.env.PROBES[commands%8]
        score = (commands[...,0]//8!=commands[...,1]//8)*2 - np.abs(speed-.65).sum(2)
        kept = options[rows,score.argmax(1)]
    return kept


class Filter:
    def __init__(self,model):
        i,j = np.triu_indices(22)
        self.grid = np.column_stack((i,j-i,21-j))/21.
        self.empty = np.flatnonzero((i==7)&(j==14)).item()
        self.sqrt = np.sqrt(self.grid)
        self.sensor = model.likelihood.mean(1)
        self.calendar = model.calendar

    def encode(self,x):
        state = np.full((len(x),2),self.empty,dtype=np.uint8)
        for t,token in enumerate(x.T):
            if t in (3,6):
                event = self.calendar[t//3-1]
                for lane in (0,1):
                    if event&(1<<lane):
                        state[:,lane] = self.empty
            a,b = self.grid[state].transpose(1,0,2)
            w = a[:,:,None]*b[:,None,:]*self.sensor[token%64]
            for lane in (0,1):
                posterior = normalize(w.sum(2-lane))
                state[:,lane] = (np.sqrt(posterior)@self.sqrt.T).argmax(1)
        return state

    def decode(self,state):
        a,b = self.grid[state].transpose(1,0,2)
        return a[:,None,:,None]*b[:,None,None,:]


def score(train,test,calendar):
    profile,encoded = tokens(train,test)
    x = stream(encoded,calendar)
    n = len(test['seed'])
    assert x.shape==(n*ROLLS,8)
    truth = test['y']
    y = np.tile(truth,(1,9,1,1)).reshape(-1,16,8)
    geo = np.repeat(test['geometry'],ROLLS,0)
    current = Forecast(train,profile,calendar)
    blind = Forecast(train,profile,(0,0))
    result = {}
    def group(r):
        return r.reshape(n,-1).mean(1)
    def record(key,actions):
        result[key] = group(S.achieved(y,actions))
    def predict(key,memory,model=current):
        record(key,model.query(memory,geo).argmax(1))
    optimal = truth.any(2)
    result['best_action'] = group(optimal)
    result['best_common'] = truth.mean(1).max(1).mean(1)
    result['no_common'] = group(truth.sum(1).max(1)<optimal.sum(1))
    predict('recent',x[:,:0])
    predict('full',x)
    predict('blind_full',x,blind)
    predict('first_three',x[:,:3])
    plans = project(current,x)
    unaware = project(blind,x)
    predict('projection',plans)
    predict('blind_write',unaware)
    predict('blind_read',plans,blind)
    predict('blind_both',unaware,blind)
    result['pre_late_fraction'] = group(plans//64<2)
    result['pre_early_fraction'] = group(plans//64==0)
    result['changed_writes'] = group(np.any(plans!=unaware,axis=1))
    predict('first',x[:,:2])
    predict('fifo',x[:,-2:])
    predict('bookends',x[:,[0,-1]])
    predict('reservoir',S.reservoir(x))
    predict('middle',middle(x))
    single = current.query(np.arange(192,dtype=np.uint8)[:,None]).max(1)
    predict('coverage',S.coverage(x,single))
    estimator = Filter(current)
    state = estimator.encode(x)
    assert state.nbytes==plans.nbytes==2*len(x)
    record('filter',current.predict(estimator.decode(state),geo).argmax(1))
    static_filter = Filter(blind)
    record('blind_filter',blind.predict(static_filter.decode(static_filter.encode(x)),geo).argmax(1))
    best = np.zeros(len(x))
    for length in (0,1,2):
        for subset in combinations(range(8),length):
            actions = current.query(x[:,subset],geo).argmax(1)
            best = np.maximum(best,S.achieved(y,actions).mean(1))
    result['upper'] = group(best)
    if not any(calendar):
        for name in ('blind_read','blind_write','blind_both'):
            np.testing.assert_equal(result[name],result['projection'])
        np.testing.assert_equal(result['filter'],result['blind_filter'])
    for name in ('projection','blind_write','coverage','middle','fifo','first','bookends','reservoir','recent'):
        assert np.all(result[name]<=result['upper']+1e-12)
    return result


def report(scores):
    stats = dict(scores)
    best = max(CONTROLS,key=lambda k:scores[k].mean())
    for label,a,b in (('information','best_action','best_common'),('history','full','recent'),
                      ('lead','projection',best),('ceiling_gap','upper',best),
                      ('causal_gain','projection','recent'), ('vs_common','projection','best_common'),
                      ('write_effect','projection','blind_write'), ('read_effect','projection','blind_read'),
                      ('joint_effect','projection','blind_both'), ('filter_effect','filter','blind_filter'),
                      ('full_effect','full','blind_full'), ('vs_filter','projection','filter'),
                      ('vs_coverage','projection','coverage'), ('vs_fifo','projection','fifo')):
        stats[label] = scores[a]-scores[b]
    stats['recovery_margin'] = stats['causal_gain']-.7*stats['history']
    return dict(best=best,recovery=stats['causal_gain'].mean()/stats['history'].mean(),scores=S.bootstrap(stats))


def main():
    start = perf_counter()
    F.G.torch.set_num_threads(1)
    d = F.data('train')
    raw = F.D.load('train')
    fields = raw['fields'].reshape(48,3,3,2,2)
    assert np.all(fields[:,:,:,0]==fields[:,:,:1,0])
    assert np.all(fields[:,:,:,1]==fields[:,:1,:,1])
    assert np.all(raw['traces'][:,:,:,:4]==raw['traces'][:,:1,:,:4])
    assert np.array_equal(d['seed'],np.arange(74100,74148))
    rows = {}
    for name,calendar in CALENDARS.items():
        results = {}
        for fold in range(4):
            held = d['seed']%4==fold
            train,test = S.subset(d,~held),S.subset(d,held)
            for k,v in score(train,test,calendar).items():
                results.setdefault(k,np.zeros(48))[held] = v
        rows[name] = results
        for k in ('recent','best_common','best_action','no_common','fifo'):
            np.testing.assert_array_equal(results[k],rows['static'][k])
        print(name,S.rates(results),round(perf_counter()-start,2),flush=True)
    for key,a,b in [('single','left','right'),('staggered','left_then_right','right_then_left')]:
        rows[key] = {k:(rows[a][k]+rows[b][k])/2 for k in rows[a]}
    output = {k:report(v) for k,v in rows.items()}
    for name,table in output.items():
        print(name,table['best'],round(table['recovery'],4),
              {k:round(v['mean']*100,2) for k,v in table['scores'].items()},flush=True)
    files = [Path(__file__),OUT/'protocol.md',Path(F.__file__),Path(S.__file__),
             S.OUT/'diagonal_train.json',S.BUILD/'diagonal_train.npz',S.BUILD/'train.npz']
    hashes = {str(p.relative_to(S.L.ROOT)):S.L.sha(p) for p in files}
    data = dict(hashes=hashes,fixtures=d['seed'].tolist(),calendars=CALENDARS,results=output,
                elapsed=perf_counter()-start)
    with (OUT/'pilot.json').open('x') as f:
        json.dump(data,f,allow_nan=False)


if __name__=='__main__':
    main()
