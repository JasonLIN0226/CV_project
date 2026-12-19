"""Physically replay deliveries using the compact controller after interleaved writes."""
import json
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from scripts.aggregate_results import fetch_turn_feedback as F
from scripts.evaluate import fetch_turn as S

M,T,C = F.M,F.T,F.C


def weighted(table,d):
    weight = np.exp(-.5*(d-d.min()))
    return (table*weight.reshape((-1,)+(1,)*(table.ndim-1))).sum(0).argmax()


def branch(e,state,h,y,actions,vec,centers,geometry,motion,goal,committed):
    S.L.restore(e,state)
    g = (h[-1,3:5]-h[-1,:2]+[.095,0])*1000
    d = np.square((centers-vec)/32).sum(1)+np.square(geometry-g).sum(1)
    common = weighted(y[:,:,:,goal],d)
    first = common//4 if committed else weighted(y[:,:,:,goal].max(2),d)
    obj = e.data.body("object0")
    def step(act):
        return np.r_[e.step(act)[0]["observation"][:6],obj.xmat]
    trace = [step(a) for a in actions[first*4,:6]]
    latest = trace[-1]
    angle = np.degrees(np.arctan2(latest[9],latest[6]))
    start = np.degrees(h[-1,13])
    yaw = (angle-start+180)%360-180
    point = np.r_[(latest[3:5]-h[-1,3:5])*1000,yaw]
    resolution = np.array([2.,2.,1.])
    delta = (np.rint(motion[:,first]*resolution)-np.rint(point*resolution))/resolution
    near = d+np.square(delta/[1.,1.,2.]).sum(1)
    suffix = weighted(y[:,first,:,goal],near)
    idx = first*4+suffix
    trace.extend(step(a) for a in actions[idx,6:])
    return idx,np.array(trace)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    start = perf_counter()
    bank = T.read("dev")
    train,test = T.measurements(T.read("train")),T.measurements(bank)
    prior = json.loads((T.OUT/"scores_30_10.json").read_text())
    ref = json.loads((T.OUT/"feedback.json").read_text())["results"]["8"]["commands"]
    labels = C.stack_outcomes(T.utility(train,30,10)).reshape(-1,4,4,2,5)
    a,x = train["tokens"].reshape(-1,8),test["tokens"]
    gru = M.Cam.restore(lambda:C.G.Controller(10),T.WORK/"gru_30_10_17.pt",prior["times"]["gru_17"]["sha256"])
    centers = M.codebook(gru,a,3)
    _,states = M.packed(gru,a,C.stack_outcomes(T.utility(train,30,10)),centers,8)
    dec = centers[states[-1]].astype(float)
    tree = cKDTree(centers)
    settings = M.assignments(48)
    results = []
    for i,seed in enumerate(bank["seed"]):
        ids = settings[i,i]
        word = bytearray(3)
        for t in range(8):
            for j,z in enumerate(ids):
                key = 3*j
                packed = int.from_bytes(word,"little")
                v = (packed>>key)&7
                cur = torch.tensor(centers[v:v+1]) if t else gru.initial(1)
                new = gru.step(cur,torch.tensor([x[i,z,t]],dtype=torch.uint8))
                k = int(tree.query(new.numpy()[0])[1])
                word[:] = ((packed&~(7<<key)) | (k<<key)).to_bytes(3,"little")
        requested = i%8
        z = ids[requested]
        k = (int.from_bytes(word,"little")>>(3*requested))&7
        p = S.parameters(int(seed))
        goal = i%5
        for face in (0,1):
            e,state,h = S.setup(p,face)
            np.testing.assert_array_equal(state,bank["state"][i,face])
            S.set_world(e,p,state,h,z)
            actions = []
            for name in ("corrected","same_prefix"):
                idx,trace = branch(e,state,h,labels[:,:,:,face],S.ACTIONS,centers[k].astype(float),
                                    dec,C.geometry(train)[:,face],train["first"][:,face].reshape(-1,4,3),
                                    goal,name=="same_prefix")
                assert idx==ref[name+"_17"][18*i+z][5*face+goal]
                np.testing.assert_array_equal(trace,bank["traces"][i,face,z,idx])
                actions.append(int(idx))
            results.append(dict(seed=int(seed),station=requested,world=int(z),goal=goal,face=face,
                                state=word.hex(),actions=actions))
    with (T.OUT/"live.json").open("x") as f:
        json.dump(dict(cases=results,deliveries=2*len(results),seconds=perf_counter()-start,source=T.sha(__file__),
                       reference=T.sha(T.OUT/"feedback.json")),f)


if __name__=="__main__":
    main()
