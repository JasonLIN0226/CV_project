"""Two channels, two bits each. Quantization within the collision calibration interface."""
import json
import numpy as np

from scripts.aggregate_results import physical_fetch_bandwidth as W

I, J, C, F = W.I, W.J, W.C, W.F


def encode(a, b, unit):
    def observations(bank):
        gripper = bank['cal_traces'][...,0]-bank['cal_history'][:,:,-1,0,None,None,None]
        endpoint = J.probes(bank)
        if unit>0:
            gripper = np.rint(gripper/unit)*unit
            endpoint = np.rint(endpoint/unit)*unit
        return gripper, endpoint
    gt,pt = observations(a)
    gd,pd = observations(b)
    center = gt.reshape(-1,8,26).mean(0)
    axes = []
    for i in range(8):
        mat = gt[...,i,:].reshape(-1,26)-center[i]
        axis = np.linalg.svd(mat,full_matrices=False)[2][0]
        axes.append(axis*np.sign(axis[abs(axis).argmax()]))
    axes = np.array(axes)
    def project(g):
        return ((g-center)*axes).sum(4)
    def code(train, obs):
        edges = np.quantile(train.reshape(-1,8),[.25,.50,.75],axis=0)
        return J.expand((obs[...,None,:]>=edges).sum(3))
    train = project(gt)
    bins = 4*code(pt,pd)+code(train,project(gd))
    tag = b['order'][:,:8].repeat(9,axis=0)
    x = (tag*16+np.take_along_axis(bins,tag,axis=1)).astype(np.uint8)
    return bins,x,b['success'].reshape(-1,16,5)


def run(a,b,unit):
    from scripts.evaluate import physical_fetch_gru as G
    bins,xt,yt = encode(a,a,unit)
    _,x,y = encode(a,b,unit)
    models, calibration = {}, {}
    for n in (2,3,8):
        m, cv = I.model_for(bins,xt[:,:n],yt,True)
        models[n] = m
        calibration[n] = dict(gamma=m.gamma,cv=cv)
    model = W.Conditional(models)
    v, logs, fits = {}, {}, {}
    def save(k,p):
        v[k] = J.scores(y,p)
        logs[k] = p.tolist()
    save('recent',np.tile(yt.mean(0).argmax(0),(len(x),1)))
    save('full',model.predict(x).argmax(1))
    v['history_gain'] = v['full']-v['recent']
    v['joint_gain'] = J.L.factors(b['success'])['joint_gain']
    best = None
    if min(v['joint_gain'].mean(), v['history_gain'].mean())>=.15:
        for k,flag in [('causal',False),('hindsight',True)]:
            p, mem = C.reference(model,x,flag)
            assert mem.nbytes==len(mem)*2
            save(k,p)
        idx = x.astype(int)//16%8
        rules = C.simple(x)
        rules['fastest'] = C.select_by(idx)
        rules['medium_fast'] = C.select_by(-np.minimum(abs(idx-3),abs(idx-6)))
        rules['contact'] = rules['first']
        rules['high_response'] = rules.pop('motion')
        rules.update({f'balanced_{i}':J.balanced(x,i) for i in range(8)})
        for k,sel in rules.items():
            save(k,model.predict(np.take_along_axis(x,sel,axis=1)).argmax(1))
        zt,z = I.packed(xt,True),I.packed(x,True)
        g,_ = J.tune(((zt[:,None]-zt[None])**2).sum(2),yt,[.0001,.0005,.001,.005,.01,.03,.1,.3,1.,3.])
        save('stream',J.probabilities(((z[:,None]-zt[None])**2).sum(2),yt,g).argmax(1))
        for seed in I.SEEDS:
            r = G.fit(xt,yt,x,seed=seed)
            save('gru_'+str(seed),r['decisions'])
            fits[seed] = dict(state=r['state'].tolist(),seconds=r['seconds'],parameters=r['parameter_count'])
        v['gru'] = np.mean([v['gru_'+str(seed)] for seed in I.SEEDS],axis=0)
        best = max([*rules,'recent','stream','gru'],key=lambda k:v[k].mean())
        v['gap'] = v['causal']-v[best]
        v['excess'] = v['causal']-.7*v['full']-.3*v['recent']
        pairs = np.array(list(W.combinations(range(8),2)))
        opts = model.predict(x[:,pairs].reshape(-1,2)).argmax(1).reshape(len(x),-1,5)
        v['pair_bound'] = np.take_along_axis(y,opts,axis=1).mean(2).max(1).reshape(-1,9).mean(1)
        v['potential'] = v['pair_bound']-v[best]
        assert (v['pair_bound']+1.e-10>=v['causal']).all()
    keys = ('recent','full','history_gain','causal','hindsight','gru','stream','gap','potential')
    print(unit,best,{k:round(float(v[k].mean())*100,2) for k in keys if k in v},flush=True)
    return dict(best=best,metrics=C.summarize(v),logs=logs,fits=fits,calibration=calibration)


if __name__=='__main__':
    a,b = J.read('train'),J.read('dev')
    data = {key:run(a,b,s) for key,s in [('sim',0.),('tenth',.0001),('mm',.001)]}
    effects = {k:np.subtract(data[k]['metrics']['full']['families'],data['mm']['metrics']['full']['families'])
               for k in data}
    effects['recent'] = np.zeros(len(b['seed']))
    with (C.OUT/'proprioception.json').open('x') as f:
        json.dump(dict(results=data,effects=C.summarize(effects),source=F.sha(__file__),
                       protocol=F.sha(C.OUT/'proprioception.md')),f,allow_nan=False)
