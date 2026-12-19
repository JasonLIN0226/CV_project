"""Independent end-to-goal geometry, prefix and family resampling checks for the servo study."""
from pathlib import Path
import json
import numpy as np

from scripts.evaluate import physical_fetch_servo_test as test

S,L,M = test.S,test.L,test.M


def verify():
    report=json.loads(test.OUTPUT.read_text())
    rule=json.loads(test.RULE.read_text())
    assert report["rule"]==L.sha(test.RULE)
    assert rule["hashes"]==test.sources()
    path=S.WORK/"executions.npz"
    assert report["data"]==L.sha(path)
    assert report["inputs"]==L.sha(L.OUT/"load_dev.json")
    orig=S.source("dev")
    test.initialize()
    with np.load(path,allow_pickle=False) as z:
        motion={k:z[k] for k in z.files}
    v,n=rule["prefix"]
    trace=motion["trace"]
    baseline=orig["trace"][:,:,int(round(v*20))-5]
    np.testing.assert_array_equal(trace[:,:,:,:n],baseline[:,:,None,:n].repeat(16,axis=2))
    for k in range(16):
        commands=trace[:,:,k,:,-1]
        speed=L.SPEEDS[k]
        assert (commands[:,:,:n]==v).all()
        assert np.isin(commands[:,:,n:],[0.,speed]).all()
        assert (np.diff(commands[:,:,n:],axis=-1)<=0).all()
        assert (commands.sum(-1)<=4.45+1.e-12).all() and (commands.sum(-1)+speed>4.45).all()
        np.testing.assert_allclose((commands**2).sum(-1),motion["effort"][:,:,k])
    ids={k:np.asarray(v) for k,v in report["chosen"].items()}
    for i,j in np.ndindex((48,9)):
        prefix=baseline[i,j,n-4:n,:6]
        for mode in ("feedback","coarse","fixture","suffix"):
            x=orig["history"][i] if mode=="fixture" else prefix
            np.testing.assert_array_equal(test.recommend(x,mode),ids[mode][i,j])
    e=L.env()
    tbl=e.model.body("table0")
    size=e.model.geom(tbl.geomadr[0]).size[:2]
    scores={}
    for name,record in (("original",orig),("suffix",motion)):
        positions=record["trace"][...,3:6]
        failed=((np.abs(positions[...,:2]-tbl.pos[:2])>size).any((-1,-2)) | (positions[...,2]<.39).any(-1))
        np.testing.assert_array_equal(failed,record["violation"])
        end=positions[:,:,:,-1]-orig["history"][:,-1,None,None,3:6]
        error=np.sqrt(((end[...,None,:]-np.array(report["goals"]))**2).sum(-1))
        np.testing.assert_allclose(error,record["distance"],rtol=0,atol=1.e-14)
        accepted=(error<.05)&(~failed[...,None])
        np.testing.assert_array_equal(accepted,record["success"])
        for arm in (("original",) if name=="original" else test.ARMS):
            hits=np.take_along_axis(accepted,ids[arm][:,:,None],2)[:,:,0]
            scores[arm]=hits.mean((1,2))*100
        scores["constant_ceiling" if name=="original" else "tap_ceiling"]=accepted.max(2).mean((1,2))*100
    repetitions=np.random.default_rng(191223).choice(48,size=(20_000,48))
    weights=np.stack([(repetitions==i).sum(1) for i in range(48)],axis=-1)/48
    def check(row,values):
        expected=np.r_[values.mean(),np.quantile(weights@values,[.025,.975])]
        np.testing.assert_allclose(expected,[row[k] for k in ("mean","lo","hi")],rtol=0,atol=1.e-11)
        np.testing.assert_allclose(row["by_reset"],values,rtol=0,atol=1.e-11)
    for key,values in scores.items():
        check(report["metrics"][key]["success_pp"],values)
    for key,item in report["paired_pp"].items():
        a,b=key.split("_minus_")
        check(item,scores[a]-scores[b])
    output=dict(source=L.sha(Path(__file__)),results=L.sha(test.OUTPUT),n_reset=48,
                matched_sibling_prefixes=48*9,suffix_outcomes=48*9*16*15,original_outcomes=48*9*16*15,
                interval_checks=len(scores)+len(report["paired_pp"]))
    test.archive(L.OUT/"servo_verification.json",output)
    print(output)


if __name__=="__main__":
    verify()
