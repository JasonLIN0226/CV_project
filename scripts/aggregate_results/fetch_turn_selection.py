"""Replay the frozen world model crossing record identities and measured responses."""
import json
import numpy as np
import torch

from scripts.aggregate_results import fetch_turn_camera as R
T,C = R.T,R.C


def select_from(source,mem):
    matches = source[:,None,:]//16==mem[:,:,None]//16
    assert (matches.sum(2)==1).all()
    return np.take_along_axis(source,matches.argmax(2),1)


def estimates(model,x,z,y):
    a,m = C.projection(model,x)
    b,n = C.projection(model,z)
    np.testing.assert_array_equal(m,select_from(x,m))
    np.testing.assert_array_equal(n,select_from(z,n))
    arm = dict(s00=a,s11=b,s01=model(select_from(z,m)).argmax(1),s10=model(select_from(x,n)).argmax(1))
    stats = {k:C.score(y,act).reshape(-1,18,10).mean((1,2)) for k,act in arm.items()}
    same = (m//16==n//16).all(1)
    assert (arm["s10"][same]==a[same]).all() and (arm["s01"][same]==b[same]).all()
    stats["switch"] = (~same).reshape(-1,18).mean(1)
    stats["action_switch"] = (a!=b).reshape(-1,18,10).mean((1,2))
    return stats


def summary(results,before,after):
    raw = {k:np.mean([r[k] for r in results],axis=0) for k in results[0]}
    for k,r in (("s00",before),("s11",after)):
        np.testing.assert_allclose(raw[k],r["stats"]["project"]["families"])
    raw["ids_first"] = raw["s10"]-raw["s00"]
    raw["ids_last"] = raw["s11"]-raw["s01"]
    raw["content_first"] = raw["s01"]-raw["s00"]
    raw["content_last"] = raw["s11"]-raw["s10"]
    raw["ids"] = .5*(raw["ids_first"]+raw["ids_last"])
    raw["content"] = .5*(raw["content_first"]+raw["content_last"])
    raw["interaction"] = raw["ids_last"]-raw["ids_first"]
    raw["total"] = raw["s11"]-raw["s00"]
    raw["gru_change"] = np.array(after["stats"]["gru"]["families"])-before["stats"]["gru"]["families"]
    raw["gap_change"] = raw["total"]-raw["gru_change"]
    np.testing.assert_allclose(raw["ids"]+raw["content"],raw["total"],atol=1e-14)
    return {k:T.ci(v) for k,v in raw.items()}


def record(x):
    a = np.full((48,18,8),-1)
    for i,w,t,v,*_ in x:
        assert a[i,w,t]<0
        a[i,w,t] = v
    assert np.all((a>=0)&(a<256))
    return a.reshape(-1,8).astype(np.uint8)


def main():
    torch.set_num_threads(1)
    paths = ["scores_30_10","camera_scores","camera","reseat","reseat_scores"]
    native,view,original,perturbed,test = [json.loads((T.OUT/(k+".json")).read_text()) for k in paths]
    m = T.measurements(T.read("dev"))
    y = C.stack_outcomes(T.utility(m,30,10))
    out = {}
    for arm,x,z,ref in [("direct",m["tokens"].reshape(-1,8),record(perturbed["direct"]),native),
                        ("rgb",record(original["measurements"]),record(perturbed["measurements"]),view)]:
        assert np.all(x//16==z//16)
        per_seed = []
        for s in T.SEEDS:
            frozen = R.restore(C.Outcomes,T.WORK/f"world_30_10_{s}.pt",native["times"][f"model_{s}"]["sha256"])
            stats = estimates(C.Frozen(frozen),x,z,y)
            for key,src in [("s00",ref),("s11",test[arm])]:
                np.testing.assert_allclose(stats[key],src["stats"][f"project_{s}"]["families"])
            per_seed.append(stats)
        out[arm] = summary(per_seed,ref,test[arm])
    with (T.OUT/"selection.json").open("x") as f:
        json.dump(dict(out,source=T.sha(__file__),plan=T.sha(T.OUT/"selection.md"),
                       inputs={k:T.sha(T.OUT/(k+".json")) for k in paths}),f,allow_nan=False)


if __name__=="__main__":
    main()
