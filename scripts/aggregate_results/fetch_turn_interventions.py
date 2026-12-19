"""Change only the source of calibration and verify selected physical actions."""
import json
from itertools import product
from time import perf_counter

import numpy as np
from scripts.aggregate_results import fetch_turn as T

OUT = T.OUT
SETTINGS = list(product((0,1),(-1,0,1),(-1,0,1)))


def donor_weights(factor):
    g = np.array(SETTINGS)
    match = np.zeros((2,18,18),bool)
    for face in (0,1):
        drop = dict(lateral=[2-face],longitudinal=[1+face],surface=[0],all=[0,1,2])[factor]
        values = np.delete(g,drop,axis=1)
        match[face] = (values[:,None]==values[None,:]).all(-1)
    assert (match.sum(2)==dict(lateral=3,longitudinal=3,surface=2,all=18)[factor]).all()
    return match/match.sum(2,keepdims=True)


def metric(y,a):
    n = len(y)
    assert a.shape==(n,2,18,5)
    matched = np.take_along_axis(y,a[:,:,:,None,:],3)[:,:,:,0]
    tables = np.take_along_axis(y[:,:,:,None],a[:,:,None,:,None,:],4)[...,0,:]
    np.testing.assert_array_equal(matched,tables[:,:,np.arange(18),np.arange(18)])
    rates = dict(matched=matched.mean((1,2,3)))
    for factor in ("lateral","longitudinal","surface","all"):
        w = donor_weights(factor)
        rates[factor] = (tables*w[None,:,:,:,None]).sum(3).mean((1,2,3))
        rates[factor+"_effect"] = rates["matched"]-rates[factor]
    return rates


def decisions(logs,k,n):
    return np.array(logs[k]["actions"]).reshape(n,18,2,5).transpose(0,2,1,3)


def swaps(res,y):
    from scripts.aggregate_results.fetch_turn_controls import reactive,stack_outcomes
    tr,dv = (T.measurements(T.read(k)) for k in ("train","dev"))
    public = lambda x: {k:x[k] for k in ("geometry","first")}
    base,feedback = reactive(public(tr),public(dv),stack_outcomes(T.utility(tr,30,10)))
    np.testing.assert_array_equal(base,res["logs"]["recent"]["actions"])
    np.testing.assert_array_equal(feedback,res["logs"]["react"]["actions"])
    metrics = {}
    for name in ("recent","react","compact","gru","full","project","face_last","priority","turn_face"):
        rows = []
        for k in ([name] if name in res["logs"] else [f"{name}_{s}" for s in T.SEEDS]):
            a = decisions(res["logs"],k,len(y))
            if name=="react":
                rates = np.take_along_axis(y,a[:,:,:,None,:],3)[:,:,:,0].mean((1,2,3))
                row = dict(matched=rates)
                for factor in ("lateral","longitudinal","surface","all"):
                    row[factor] = rates.copy()
                    row[factor+"_effect"] = rates-row[factor]
            else:
                row = metric(y,a)
            np.testing.assert_allclose(row["matched"],res["stats"][k]["families"])
            if name in ("recent","react"):
                for field,x in row.items():
                    if field.endswith("_effect"):
                        np.testing.assert_allclose(x,0.,atol=1e-14)
            rows.append(row)
        metrics[name] = {k:T.ci(np.mean([r[k] for r in rows],0)) for k in rows[0]}
    return metrics


def live(bank,y,res):
    from scripts.evaluate import fetch_turn as sim
    from scripts.aggregate_results.fetch_turn_controls import knn,stack_outcomes,geometry
    train = T.measurements(T.read("train"))
    yt = stack_outcomes(T.utility(train,30,10)).reshape(-1,4,4,2,5)
    start = perf_counter()
    archive = []
    signals = geometry(train)
    for i,seed in enumerate(bank["seed"]):
        p = sim.parameters(int(seed))
        for face in (0,1):
            e,state,h = sim.setup(p,face)
            np.testing.assert_array_equal(state,bank["state"][i,face])
            j = (i+7*face)%18
            g = (i+face)%5
            sim.set_world(e,p,state,h,j)
            entry = dict(world=j,goal=g,face=face,seed=int(seed),methods={})
            for name in ("react","project_17","full_17","compact","gru_17"):
                index = decisions(res["logs"],name,len(y))[i,face,j,g]
                if name=="react":
                    sim.L.restore(e,state)
                    geo = (h[-1,3:5]-h[-1,:2]+[.095,0])*1000
                    x = signals[:,face]
                    prefix = knn(x,geo[None],yt[:,:,:,face].max(2),1.).reshape(4,5)[:,g].argmax()
                    trace = []
                    obj = e.data.body("object0")
                    for a in sim.ACTIONS[prefix*4,:6]:
                        trace.append(np.r_[e.step(a)[0]["observation"][:6],obj.xmat])
                    cur = trace[-1]
                    yaw = (np.degrees(np.arctan2(cur[9],cur[6]))-90*face+180)%360-180
                    z = np.r_[(cur[3:5]-h[-1,3:5])*1000,yaw]
                    v = train["first"][:,face].reshape(-1,4,3)[:,prefix]
                    scale = np.array([2,2,1])
                    tr = np.c_[x,np.rint(v*scale)/scale]
                    q = np.r_[geo,np.rint(z*scale)/scale]
                    suffix = knn(tr,q[None],yt[:,prefix,:,face],[1,1,1,1,2]).reshape(4,5)[:,g].argmax()
                    assert index==prefix*4+suffix
                    for a in sim.ACTIONS[index,6:]:
                        trace.append(np.r_[e.step(a)[0]["observation"][:6],obj.xmat])
                    trace = np.array(trace)
                else:
                    trace = sim.execute(e,state,index)
                np.testing.assert_array_equal(trace,bank["traces"][i,face,j,index])
                final = trace[-1]
                target = h[-1,3:6]+[-.09,0,0]
                dist = np.linalg.norm(final[3:6]-target)
                yaw = np.degrees(np.arctan2(final[9],final[6]))
                angle = abs((yaw-90*face-T.GOALS[g]+180)%360-180)
                outside = (np.abs(trace[:,3:5]-bank["table"][i,:2])>bank["half"][i,:2]).any()
                safe = (not outside) and trace[:,5].min()>=.39
                success = bool(safe and dist<.03 and angle<=10 and final[14]>=np.cos(np.deg2rad(10)))
                assert success==y[i,face,j,index,g]
                entry["methods"][name] = [int(index),success]
            archive.append(entry)
    return dict(cases=archive,executions=5*len(archive),seconds=perf_counter()-start,
                simulation=T.sha(sim.__file__))


def main():
    bank = T.read("dev")
    result = OUT/"scores_30_10.json"
    res = json.loads(result.read_text())
    y = T.utility(T.measurements(bank),30,10)
    output = dict(source=T.sha(__file__),plan=T.sha(OUT/"interventions.md"),scores=T.sha(result),
                  swaps=swaps(res,y),replay=live(bank,y,res))
    with (OUT/"interventions.json").open("x") as f:
        json.dump(output,f,allow_nan=False)


if __name__=="__main__":
    main()
