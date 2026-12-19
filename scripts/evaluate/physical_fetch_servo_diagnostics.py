"""Descriptive analysis of actual puck motion and paired distance changes."""
from pathlib import Path
import json
import numpy as np

from scripts.evaluate import physical_fetch_servo_test as study


def main():
    rule=json.loads(study.RULE.read_text())
    result=json.loads(study.OUTPUT.read_text())
    src=study.S.source("dev")
    bank=study.S.WORK/"executions.npz"
    assert study.L.sha(bank)==result["data"]
    with np.load(bank,allow_pickle=False) as z:
        trace=z["trace"]
        distance=z["distance"]
        hits=z["success"]
    n=rule["prefix"][1]
    before=trace[:,:,0,:n,3]-src["history"][:,-1,None,None,3]
    def action(which):
        return np.array(result["chosen"][which])
    def get(table,which):
        return np.take_along_axis(table,action(which)[:,:,None],axis=2)[:,:,0]
    feedback=get(hits,"feedback")
    pre=get(hits,"suffix")
    gap=get(distance,"feedback")-get(distance,"suffix")
    draws=np.random.default_rng(191223).integers(0,48,(20_000,48))
    info=dict(source=study.L.sha(Path(__file__)),primary=study.L.sha(study.OUTPUT),
              min_forward_at_switch_mm=1000*before[:,:,-1].min(),
              max_forward_at_switch_mm=1000*before[:,:,-1].max(),
              max_before_switch_mm=1000*before.max(),
              same_menu_distance_difference_mm=study.stat(gap*1000,draws),
              new_successes=int(np.sum(feedback&~pre)),lost_successes=int(np.sum(pre&~feedback)),
              request_cases=feedback.size,
              changed_commands=int((action("feedback")!=action("suffix")).sum()),
              varying_by_sibling=int(np.sum(np.ptp(action("feedback"),axis=1)>0)))
    study.archive(study.L.OUT/"servo_sensitivity.json",info)
    print({k:v for k,v in info.items() if type(v)!=dict})
    print({k:v for k,v in info["same_menu_distance_difference_mm"].items() if k!="by_reset"})


if __name__=="__main__":
    main()
