"""Frozen controllers under shifts in calibration alignment and observation channel."""
import json
import numpy as np
import torch
from scripts.aggregate_results import fetch_turn_camera as R

T,C = R.T,R.C


def main():
    torch.set_num_threads(1)
    path = T.OUT/"reseat.json"
    res = json.loads(path.read_text())
    native = json.loads((T.OUT/"scores_30_10.json").read_text())
    cam = json.loads((T.OUT/"camera_scores.json").read_text())
    assert res["dev"]==T.sha(T.OUT/"dev.json") and res["traces"]==T.sha(T.WORK/"reseat.npz")
    assert res["source"]==T.sha(T.ROOT/"scripts/evaluate/fetch_turn_reseat.py")
    assert res["sensor"]==T.sha(T.ROOT/"scripts/evaluate/fetch_turn_camera.py")
    assert res["plan"]==T.sha(T.OUT/"reseat.md")
    assert cam["native_replayed"] and cam["source"]==T.sha(R.__file__)
    dev = T.read("dev")
    a,b = T.measurements(T.read("train")),T.measurements(dev)
    train = a["tokens"].reshape(-1,8)
    yt,y = [C.stack_outcomes(T.utility(x,30,10)) for x in (a,b)]
    bank = np.load(T.WORK/"reseat.npz")
    np.testing.assert_array_equal(bank["jitter"],res["jitter"])
    motion = bank["trace"]
    assert motion.shape==(48,8,18,20,15)
    last = motion[:,:,:,-1]
    yaw = np.degrees(np.arctan2(last[...,9],last[...,6]))-90*(dev["order"][:,:,None]//8)
    yaw = (yaw+180)%360-180
    outside = abs(motion[...,3:5]-dev["table"][:,None,None,None,:2])>dev["half"][:,None,None,None,:2]
    invalid = outside.any((-2,-1))|(motion[...,5].min(-1)<.39)|(last[...,14]<np.cos(np.deg2rad(10)))
    gold = (16*dev["order"][:,:,None]+np.where(invalid,15,(np.rint(yaw/7.5)+7).clip(0,14))).transpose(0,2,1)
    inputs = {}
    for method,key in [("direct","direct"),("rgb","measurements")]:
        x = np.zeros_like(b["tokens"])
        seen = np.zeros_like(x,bool)
        for i,w,t,token,*_ in res[key]:
            assert not seen[i,w,t] and token//16==dev["order"][i,t]
            seen[i,w,t] = True
            x[i,w,t] = token
        assert seen.all()
        inputs[method] = x
    np.testing.assert_array_equal(inputs["direct"],gold)
    d = dict(agreement=T.ci(inputs["direct"]==inputs["rgb"]),invalid_direct=int(invalid.sum()),
             invalid_rgb=int(np.count_nonzero(inputs["rgb"]%16==15)),motion=T.sha(path),
             code=T.sha(__file__),orig=T.sha(T.OUT/"scores_30_10.json"),camera=T.sha(T.OUT/"camera_scores.json"))
    for method,x in inputs.items():
        record = R.replay(x.reshape(-1,8),native,train,y,yt,False)
        prev = native if method=="direct" else cam
        for k in ("project","full","compact","gru","turn_face","priority"):
            gap = np.array(record["stats"][k]["families"])-prev["stats"][k]["families"]
            record["stats"][k+"_vs_repeatable"] = T.ci(gap)
        record["swaps"] = R.I.swaps(record,T.utility(b,30,10))
        d[method] = record
    with (T.OUT/"reseat_scores.json").open("x") as f:
        json.dump(d,f,allow_nan=False)


if __name__=="__main__":
    main()
