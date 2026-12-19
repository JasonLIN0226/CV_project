"""Zero-fit optical sensor transfer with independent replay of instrumented decisions."""
import json
from time import perf_counter

import numpy as np
import torch

from scripts.aggregate_results import fetch_turn_controls as C
from scripts.aggregate_results import fetch_turn_interventions as I
from scripts.aggregate_results import fetch_turn as T


def unpack(x,m):
    assert x["plan"]==T.sha(T.OUT/"camera.md") and x["source"]==T.sha(T.ROOT/"scripts/evaluate/fetch_turn_camera.py")
    assert x["dev"]==T.sha(T.OUT/"dev.json")
    data = np.zeros_like(m["tokens"])
    seen = np.zeros_like(data,dtype=bool)
    errors = []
    for i,w,t,code,angle,n in x["measurements"]:
        assert not seen[i,w,t] and code//16==m["tokens"][i,w,t]//16
        data[i,w,t] = code
        seen[i,w,t] = True
        if angle is not None:
            errors.append(abs((angle-m["yaw"][i,w,t]+45)%90-45))
        else:
            assert n<80 and code%16==15
    assert seen.all()
    return data.reshape(-1,8),dict(missing=int((data%16==15).sum()),
                    agreement=T.ci((data==m["tokens"]).mean(2)),n=data.size,
                    median=float(np.median(errors)),p95=float(np.percentile(errors,95)))


def restore(cls,path,digest):
    assert T.sha(path)==digest
    model = cls()
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False)


def replay(x,orig,train,y,yt,sensor):
    out,raw,choices,changes = {},{},{},{}
    n = len(x)//18
    def record(k,act):
        native = np.array(orig["logs"][k]["actions"])
        if sensor:
            np.testing.assert_array_equal(act,native)
        changes[k] = T.ci((act!=native).reshape(n,-1))
        choices[k] = dict(actions=act.tolist())
        raw[k] = C.score(y,act).reshape(n,-1).mean(1)
    for k in ("prior","recent","react"):
        record(k,np.array(orig["logs"][k]["actions"]))
    act,_,table = C.compact(train,x,yt)
    np.testing.assert_array_equal(table,orig["logs"]["compact"]["lookup"])
    record("compact",act)
    names = []
    for s in T.SEEDS:
        gru = restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{s}.pt",orig["times"][f"gru_{s}"]["sha256"])
        model = restore(C.Outcomes,T.WORK/f"world_30_10_{s}.pt",orig["times"][f"model_{s}"]["sha256"])
        frozen = C.Frozen(model)
        rules = [("empty",x[:,:0]),("full",x),*C.rules(train,x,yt)]
        names = [key for key,_ in rules]+["gru","project","advance","subset"]
        for k,mem in rules:
            record(f"{k}_{s}",frozen(mem).argmax(1))
        record(f"gru_{s}",gru.predict(torch.tensor(x))[1].argmax(1).numpy())
        for advance,k in [(False,"project"),(True,"advance")]:
            record(f"{k}_{s}",C.projection(frozen,x,advance)[0])
        raw[f"subset_{s}"] = C.subsets(frozen,x,y)[0].reshape(n,18).mean(1)
        if sensor:
            np.testing.assert_allclose(raw[f"subset_{s}"],orig["stats"][f"subset_{s}"]["families"])
    for name in names:
        raw[name] = np.mean([raw[f"{name}_{s}"] for s in T.SEEDS],0)
    top = max(orig["controls"],key=lambda k:raw[k].mean())
    recent = max(["prior","empty","recent"],key=lambda k:raw[k].mean())
    raw["history"] = raw["full"]-raw[recent]
    raw["recovery_margin"] = raw["project"]-raw[recent]-.7*raw["history"]
    raw["lead"] = raw["project"]-raw[top]
    raw["upper_lead"] = raw["subset"]-raw[top]
    for name in ("full","project","gru","compact","face_last","priority","turn_face"):
        raw[name+"_vs_sensor"] = raw[name]-np.array(orig["stats"][name]["families"])
        raw[name+"_vs_late"] = raw[name]-np.array(orig["stats"]["late_state"]["families"])
    return dict(stats={k:T.ci(v) for k,v in raw.items()},best=top,baseline=recent,
                recovery=float((raw["project"]-raw[recent]).mean()/raw["history"].mean()),
                changes=changes,logs=choices)


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    result = T.OUT/"scores_30_10.json"
    orig = json.loads(result.read_text())
    camera = T.OUT/"camera.json"
    train,dev = (T.measurements(T.read(k)) for k in ("train","dev"))
    a,b = (d["tokens"].reshape(-1,8) for d in (train,dev))
    ut,ud = (T.utility(d,30,10) for d in (train,dev))
    yt,y = C.stack_outcomes(ut),C.stack_outcomes(ud)
    x,stats = unpack(json.loads(camera.read_text()),dev)
    replay(b,orig,a,y,yt,True)
    outcome = replay(x,orig,a,y,yt,False)
    outcome.update(swaps=I.swaps(outcome,ud),detection=stats,seconds=perf_counter()-start,
                   native_replayed=True,camera=T.sha(camera),native=T.sha(result),source=T.sha(__file__),
                   scorer=T.sha(C.__file__),swapper=T.sha(I.__file__))
    with (T.OUT/"camera_scores.json").open("x") as f:
        json.dump(outcome,f,allow_nan=False)


if __name__=="__main__":
    main()
