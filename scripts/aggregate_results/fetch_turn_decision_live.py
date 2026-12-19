"""Replay learned action heads with only measurements from the chosen branch."""
import json
from time import perf_counter
import numpy as np
import torch
from torch import nn

from scripts.aggregate_results import fetch_turn_decision as D
from scripts.evaluate import fetch_turn as S

T,M,K,C = D.T,D.M,D.K,D.C


def restore(archive,key):
    path = T.WORK/(key+"_decision.pt")
    assert T.sha(path)==archive["receipts"][key]["sha256"]
    packet = torch.load(path,weights_only=True,map_location="cpu")
    net = nn.ModuleList([D.network(12),D.network(19)])
    net.load_state_dict(packet["model"])
    return net.eval(),packet["norm"]


def drive(e,state,h,model,code,face,goal):
    heads,(mu,sd) = model
    S.L.restore(e,state)
    x = torch.zeros(12)
    x[:2] = torch.tensor((h[-1,3:5]-h[-1,:2]+[.095,0])*1000)
    x[2+face] = 1.
    if code is not None:
        x[4+int(code)] = 1.
    i = int(heads[0](x).reshape(4,5)[:,goal].argmax())
    body = e.data.body("object0")
    def step(a):
        return np.r_[e.step(a)[0]["observation"][:6],body.xmat]
    path = [step(a) for a in S.ACTIONS[4*i,:6]]
    obs = path[-1]
    xy = np.rint((obs[3:5]-h[-1,3:5])*2000)/2
    turn = (np.rad2deg(np.arctan2(obs[9],obs[6]))-90*face+180)%360-180
    z = (torch.tensor(np.r_[xy,np.rint(turn)],dtype=torch.float32)-mu)/sd
    feat = torch.cat((x,torch.eye(4)[i],z))
    j = int(heads[1](feat).reshape(4,5)[:,goal].argmax())
    idx = 4*i+j
    path.extend(step(a) for a in S.ACTIONS[idx,6:])
    return idx,np.array(path)


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(1)
    data = json.loads((T.OUT/"decision.json").read_text())
    assert data["source"]==T.sha(D.__file__)
    models = {k:restore(data,k+"_17") for k in ("filter","gru","empty")}
    bank = T.read("dev")
    train = T.measurements(T.read("train"))["tokens"].reshape(-1,8)
    tokens = T.measurements(bank)["tokens"].reshape(-1,8)
    settings = M.assignments(48)
    recorded = json.loads((T.OUT/"scores_30_10.json").read_text())
    net = M.Cam.restore(lambda:C.G.Controller(10),T.WORK/"gru_30_10_17.pt",recorded["times"]["gru_17"]["sha256"])
    centers = M.codebook(net,train,3)
    _,trial = M.packed(net,tokens,np.zeros((len(tokens),16,10)),centers,8)
    M.audit_packing(net,tokens,settings[:,:48],centers,trial)
    state = K.verify_packing(np.load(T.OUT/"compact_fit.npz")["table"],tokens,settings[:,:48])
    results = []
    for i,seed in enumerate(bank["seed"]):
        j,goal = i%8,i%5
        z = settings[i,i,j]
        codes = dict(filter=K.decode(state)[i,i,j],gru=trial[-1,18*i+z],empty=None)
        p = S.parameters(int(seed))
        for face in range(2):
            e,initial,h = S.setup(p,face)
            np.testing.assert_array_equal(initial,bank["state"][i,face])
            S.set_world(e,p,initial,h,z)
            for name,model in models.items():
                index,path = drive(e,initial,h,model,codes[name],face,goal)
                assert index==data["commands"][name+"_17"][18*i+z][5*face+goal]
                np.testing.assert_array_equal(path,bank["traces"][i,face,z,index])
                results.append(dict(fixture=int(seed),world=int(z),face=face,station=j,goal=goal,name=name,action=index))
    with (T.OUT/"decision_live.json").open("x") as f:
        json.dump(dict(deliveries=len(results),cases=results,source=T.sha(__file__),seconds=perf_counter()-start,
                       archive=T.sha(T.OUT/"decision.json")),f)


if __name__=="__main__":
    main()
