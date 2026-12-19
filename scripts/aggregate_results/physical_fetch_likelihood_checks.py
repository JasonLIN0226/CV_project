"""Independent reconstruction of coded gripper likelihoods and the late-goal decisions."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor

from scripts.aggregate_results import physical_fetch_likelihood as Q

H, P, OUT, F = Q.H, Q.P, Q.C.OUT, Q.F
PREFIXES = (5, 10, 20, 40, 80)
EDGES = np.linspace(np.log(1.2), np.log(3.), 9)
MID = np.exp(EDGES[:-1]*.5+EDGES[1:]*.5)
STATE = np.dtype([("evidence",np.float64,(2,8)),("friction",np.float64,(2,)),("count",np.uint8,(2,))],align=False)
CHECK = OUT/"likelihood_checks.json"
DRAWS = np.random.default_rng(191223).integers(0,48,(20000,48))


def files():
    paths = [Path(f) for f in [__file__,Q.__file__,H.__file__,P.__file__,H.R.__file__]]
    paths.extend(OUT/name for name in ["likelihood.md","likelihood.json","length_model.json",
                                       "length_model.md","length_train.json","length_dev.json",
                                       "collision_train.json","collision_dev.json","length.md"])
    return {str(p.resolve().relative_to(F.ROOT)):F.sha(p) for p in paths}


def join(z):
    return np.stack([np.concatenate([z[:,0,i],z[:,1,j]],axis=1)
                     for i in range(3) for j in range(3)],axis=1)


def order(draws):
    """Map one arrival to a single source calibration, independently of the estimator."""
    source = draws["order"]
    families = len(source)
    family = np.arange(families).repeat(9)
    object_id, trial = np.divmod(source[family],40)
    pair = np.arange(len(family))%9
    profile = np.where(object_id==0,pair[:,None]//3,pair[:,None]%3)
    action = draws["commands"][family[:,None],object_id,trial]
    tags = (object_id*128+action).astype(np.uint8)
    assert np.all(np.diff(np.sort(tags,axis=1),axis=1)>0)
    address = (family[:,None]*2+object_id)*3+profile
    return tags,address,trial


def measurements(draws):
    v = np.rint(draws["motion"]/.0001)
    assert np.abs(v).max()<32768
    x = v.astype(np.int16).reshape(-1,40,26,2)
    amplitude = draws["commands"].reshape(-1,40).repeat(3,axis=0)
    sig = x[:,:,2:10,1].astype(np.int32)
    direct, cmd = Q.traces(draws)
    np.testing.assert_array_equal(sig,direct)
    np.testing.assert_array_equal(amplitude,cmd)
    for i, seed in enumerate(draws["seed"]):
        rng = np.random.default_rng(88719+int(seed))
        options = np.array([a for a in range(35,96) if a%5])
        for puck in range(2):
            np.testing.assert_array_equal(draws["commands"][i,puck],rng.choice(options,40,replace=False))
        np.testing.assert_array_equal(draws["order"][i],rng.permutation(80))
    path = x.astype(float)*.0001
    vel = np.concatenate([path[:,:,:1],np.diff(path,axis=2)],axis=2)/.04
    terminal = path[:,:,-1,0]
    start = path[:,:,9,0]
    run = terminal-start
    decel = (vel[:,:,9,0]**2-vel[:,:,-1,0]**2)/(2*9.81*run.clip(min=.001))
    aux = np.stack([terminal,start,vel[:,:,:,0].max(2),run,decel,path[:,:,-1,1]],axis=-1)
    features = np.concatenate([amplitude[:,:,None]/100.,path.reshape(-1,40,52),
                               vel.reshape(-1,40,52),aux],axis=2)
    np.testing.assert_array_equal(features,H.inputs(draws))
    tag, row, trial = order(draws)
    flat = np.arange(len(amplitude)*40*2).reshape(-1,40,2)
    expected, ref_tag = H.combine(flat,draws)
    np.testing.assert_array_equal(tag,ref_tag)
    np.testing.assert_array_equal(expected,flat[row,trial])
    assert x.nbytes//amplitude.size+tag.itemsize==105
    return sig,amplitude,features,(tag,row,trial)


def lookup(train,amps,log_mass,test,queries,alpha):
    """Empirical Bayes table from training profiles, then Manhattan nearest lookup."""
    groups = np.searchsorted(EDGES[1:-1],log_mass,side="right")
    result = np.zeros((*queries.shape,8))
    support = unknown = tied = total = 0
    nearest_distance = 0
    for speed in np.unique(queries):
        rows, trials = np.where(amps==speed)
        assert len(np.unique(rows))==len(rows)>0
        counts = {}
        for row,trial in zip(rows,trials):
            counts.setdefault(tuple(train[row,trial]),np.zeros(8))[groups[row]] += 1
        tokens = np.array(sorted(counts))
        values = np.array([counts[tuple(tok)] for tok in tokens])
        rate = (values+alpha)/(values.sum(0)+len(tokens)*alpha)
        np.testing.assert_allclose(rate.sum(0),1.,atol=1e-13,rtol=0)
        selected = queries==speed
        distance = np.abs(test[selected][:,None]-tokens).sum(-1)
        margin = distance.min(1)
        near = (distance == margin[:,None])
        multiplicity = near.sum(1)
        estimate = np.einsum("ij,jk->ik",near.astype(float),rate)/multiplicity[:,None]
        result[selected] = np.log(estimate)
        support += len(tokens)
        unknown += int((margin>0).sum())
        tied += int((multiplicity>1).sum())
        total += len(margin)
        nearest_distance = max(nearest_distance,int(margin.max()))
    assert np.isfinite(result).all()
    return result,dict(training_tokens=support,episodes=total,unseen=unknown,tied=tied,max_distance=nearest_distance)


def update(state,tag,record,friction):
    """One arrival updates only its puck's accumulators."""
    rows = np.arange(len(state))
    actor = (tag>=128).astype(int)
    state["count"][rows,actor] += 1
    state["friction"][rows,actor] += friction
    state["evidence"][rows,actor] += record


def summaries(address,ll,mu):
    tag,row,trial = address
    state = np.zeros(len(tag),STATE)
    assert STATE.itemsize == 146
    for t in range(tag.shape[1]):
        r,k = row[:,t],trial[:,t]
        update(state,tag[:,t],ll[r,k],mu[r,k])
        if t+1 in PREFIXES:
            assert np.all(state["count"].sum(1)==t+1)
            assert state["count"].max()<=40
            yield t+1,state.copy()


def mean_mass(evidence,power):
    w = np.exp(power*evidence)
    return (w*MID).sum(2)/w.sum(2)


def choose(train,measured):
    sig,cmd,_,positions = measured
    labels = np.log(train["profiles"][...,1].reshape(-1))
    groups = np.arange(len(sig))//6%3
    truth = join(train["profiles"]).reshape(-1,4)[:,1::2]
    a = np.arange(len(truth))//9%3
    prior = np.array([np.exp(labels[groups!=i].mean()) for i in range(3)])[a]
    scores, fallback = {}, {}
    for alpha in (.1,1.,5.):
        ll = np.empty((*cmd.shape,8))
        for i in range(3):
            val = groups==i
            assert val.sum()==32*6 and not np.intersect1d(train["seed"][i::3],train["seed"][np.arange(96)%3!=i]).size
            ll[val],_ = lookup(sig[~val],cmd[~val],labels[~val],sig[val],cmd[val],alpha)
        states = dict(summaries(positions,ll,np.zeros_like(cmd)))
        for power in (.05,.1,.25,.5,1.):
            actual, corrected = [], []
            for state in states.values():
                pred = mean_mass(state["evidence"],power)
                actual.append(np.abs(truth-pred).mean())
                alt = np.where(state["count"]==0,prior[:,None],pred)
                corrected.append(np.abs(truth-alt).mean())
            scores[(alpha,power)] = float(np.mean(actual))
            fallback[(alpha,power)] = float(np.mean(corrected))
    return scores,fallback


def current(history):
    row = history[:,-1]
    return np.column_stack([row[:,3]-row[:,0],row[:,4]-row[:,1],row[:,6]-row[:,3]-.05])


def features(params,fixture):
    p = params.reshape(-1,4)
    geom = np.repeat(fixture,len(p)//len(fixture),axis=0)
    mu1,m1,mu2,m2 = np.exp(p).T
    ratio = m1/(m1+m2)
    return np.column_stack((p,geom,ratio,ratio**2/mu2,mu1*geom[:,2]))


def fit(train,draws,measurements):
    x = measurements[2]
    labels = np.log(train["profiles"]).reshape(-1,2)
    inverse = ExtraTreesRegressor(n_estimators=96,min_samples_leaf=2,max_features="sqrt",random_state=614,
                                  n_jobs=1).fit(x.reshape(-1,x.shape[2]),labels.repeat(40,axis=0))
    geometry = current(train["history"])
    params = join(np.log(train["profiles"]))
    z = features(params,geometry)
    np.testing.assert_array_equal(z,P.features(params,geometry).reshape(-1,10))
    forward = ExtraTreesRegressor(n_estimators=192,min_samples_leaf=2,max_features=1.,random_state=613,
                                  n_jobs=1).fit(z,train["success"].reshape(-1,80).astype(float))
    summary = H.fit_summary(x,labels,draws,labels.mean(0))
    return inverse, forward, summary


def decode(state,prior,power):
    count = state["count"]
    mu = state["friction"]/np.maximum(count,1)
    m = np.log(mean_mass(state["evidence"],power))
    return np.stack([np.where(count,mu,prior[0]),np.where(count,m,prior[1])],axis=-1).reshape(-1,4)


def interval(value):
    assert value.shape == (48,)
    return dict(mean=float(value.sum()/48),ci=np.quantile(value[DRAWS].sum(1)/48,[.025,.975]).tolist(),
                families=value.tolist())


def assess(bank,actions):
    a = np.asarray(actions)
    assert a.shape==(432,5) and 0<=a.min()<=a.max()<16
    return bank[np.arange(432)[:,None],a,np.arange(5)].reshape(48,-1).sum(1)/45


def intervals(raw,saved):
    errors = []
    for name,x in raw.items():
        stat = interval(x)
        for k in stat:
            errors.append(float(np.abs(np.subtract(stat[k],saved[name][k])).max()))
    assert max(errors)<1e-12
    return max(errors)


def evaluate(train,dev,m,prepared,previous,reference,fitted,alpha,power):
    x,cmd = m[:2]
    observed,amp,xd,positions = prepared
    tags,row,trial = positions
    labels = np.log(train["profiles"]).reshape(-1,2)
    prior = labels.mean(0)
    ll, support = lookup(x,cmd,labels[:,1],observed,amp,alpha)
    original = Q.loglike(x,cmd,labels[:,1],observed,amp,alpha)
    np.testing.assert_allclose(ll,original,rtol=0,atol=1.e-13)
    np.testing.assert_array_equal(original[row,trial],Q.ordered(original,dev[1]))
    inverse,outcome,summary = fitted
    forecasts = inverse.predict(xd.reshape(-1,xd.shape[-1])).reshape(-1,40,2)
    obs = forecasts[row,trial]
    geom = current(dev[0]["history"])
    baseline = join(np.log(train["profiles"])).reshape(-1,4)
    repeat = np.tile(baseline,(len(geom),1))
    common = outcome.predict(features(repeat,geom)).reshape(48,-1,16,5).mean(1).argmax(1).repeat(9,axis=0)
    pairs,_ = H.writes(obs,tags,outcome,prior,current(train["history"]).mean(0),False)
    y = dev[0]["success"].reshape(-1,16,5)
    truth = join(np.log(dev[0]["profiles"])).reshape(-1,4)
    results = {}
    def predict(p):
        return outcome.predict(features(p,geom)).reshape(-1,16,5).argmax(1)
    for n,state in summaries(positions,ll,forecasts[:,:,0]):
        old = previous["results"][str(n)]
        new = reference["results"][str(n)]
        params = decode(state,prior,power)
        source = Q.states(original[row,trial],tags,obs,n)
        assert sum(t.nbytes for t in source)==146*len(tags)
        for key,part in zip(("evidence","friction","count"),source):
            np.testing.assert_allclose(state[key],part,atol=1.e-12,rtol=0)
        ids = pairs[n]
        np.testing.assert_array_equal(ids,old["retained"])
        indices = np.arange(len(tags))[:,None]
        assert (ids>=0).all() and (ids<n).all() and (ids[:,0]<ids[:,1]).all()
        mean = H.summarize(obs[:,:n],tags[:,:n],prior)
        regimes = H.summarize(obs[:,:n],tags[:,:n],prior,True)
        kept = H.summarize(obs[indices,ids],tags[indices,ids],prior)
        controls = dict(recent=common,full=predict(mean),causal=predict(kept),
                        two_regimes=predict(summary.predict(regimes)))
        np.testing.assert_array_equal(controls["full"],old["actions"]["mean34"])
        for k,v in controls.items():
            np.testing.assert_array_equal(v,old["actions"][k])
        acts = dict(mean=controls["full"],likelihood=predict(params))
        for name,col in (("correct_mass",1),("correct_mu",0)):
            packed = params.copy()
            packed[:,col::2] = truth[:,col::2]
            acts[name] = predict(packed)
        for k,v in acts.items():
            np.testing.assert_array_equal(v,new["actions"][k])
        raw = {k:assess(y,v) for k,v in {**acts,**controls}.items()}
        raw["ceiling"] = y.any(1).reshape(48,-1).mean(1)
        raw["mass_mae"] = abs(np.exp(params[:,1::2])-np.exp(truth[:,1::2])).reshape(48,-1).mean(1)
        raw.update(over_mean=raw["likelihood"]-raw["mean"],over_regimes=raw["likelihood"]-raw["two_regimes"],
                   over_pair=raw["likelihood"]-raw["causal"],headroom=raw["ceiling"]-raw["likelihood"],
                   mass_value=raw["correct_mass"]-raw["likelihood"],mu_value=raw["correct_mu"]-raw["likelihood"])
        assert set(raw)==set(new["metrics"])
        error = intervals(raw,new["metrics"])
        missing = int((state["count"]==0).sum())
        results[n] = dict(byte_count=state.itemsize, count_range=[int(state["count"].min()),int(state["count"].max())],
                          missing_puck_rows=missing,rows=len(state),intervals=len(raw),max_error=error,
                          action_comparisons=(len(controls)+len(acts))*len(y)*5,
                          state_hash=sha256(state.tobytes()).hexdigest(),
                          actions_hash=sha256(acts["likelihood"].tobytes()).hexdigest(),
                          successes=int(round(2160*raw["likelihood"].mean())),
                          menu_successes=int(round(2160*raw["ceiling"].mean())),
                          paired={k:interval(value) for k,value in raw.items()})
        print(n,results[n]["successes"],error,missing,flush=True)
    return results,support


def run():
    if CHECK.exists():
        raise FileExistsError(CHECK)
    start = perf_counter()
    hashes = files()
    train,td = H.read("train")
    assert np.array_equal(train["seed"],np.arange(25100,25196))
    training = measurements(td)
    cv,changed = choose(train,training)
    alpha,power = min(cv,key=cv.get)
    robust = min(changed,key=changed.get)
    shifts = [changed[k]-v for k,v in cv.items()]
    print("chosen",alpha,power,"alternative",robust,"offset",min(shifts),max(shifts),flush=True)
    fitted = fit(train,td,training)
    train_time = perf_counter()-start
    print("training-only fits",train_time,flush=True)
    reference = json.loads((OUT/"likelihood.json").read_text())
    previous = json.loads((OUT/"length_model.json").read_text())
    assert reference["source"]==F.sha(Q.__file__) and reference["protocol"]==F.sha(OUT/"likelihood.md")
    assert previous["source"]==F.sha(H.__file__) and previous["protocol"]==F.sha(OUT/"length_model.md")
    assert (alpha,power)==(reference["alpha"],reference["power"])
    cv_error = max(abs(reference["training_mae"][str(k)]-v) for k,v in cv.items())
    assert cv_error<1.e-12 and robust==(alpha,power)
    dev = H.read("dev")
    assert np.array_equal(dev[0]["seed"],np.arange(25300,25348))
    eval_data = measurements(dev[1])
    results, support = evaluate(train,dev,training,eval_data,previous,reference,fitted,alpha,power)
    assert hashes==files()
    receipt = dict(hashes=hashes,versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
                   train_seconds=train_time,seconds=perf_counter()-start,cv_max_error=cv_error,alpha=alpha,power=power,
                   cv={str(k):v for k,v in cv.items()},matched_prior_cv={str(k):v for k,v in changed.items()},
                   cv_missing_prior=float(MID.mean()),deployed_missing_prior=float(np.exp(np.log(train["profiles"][...,1]).mean())),
                   matched_prior_selection=robust,max_cv_shift_range=max(shifts)-min(shifts),
                   gripper_signature=support,checked_records=(864+432)*80,
                   actions=sum(r["action_comparisons"] for r in results.values()),
                   intervals=sum(r["intervals"] for r in results.values()),
                   bootstrap=dict(seed=191223,draws=20000,unit="whole reset",families=48),
                   results=results)
    with CHECK.open("x") as f:
        json.dump(receipt,f,allow_nan=False,indent=2)


if __name__=="__main__":
    run()
