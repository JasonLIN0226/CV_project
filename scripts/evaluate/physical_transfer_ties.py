"""Post hoc sensitivity to lookup ties and nominally unreachable goals."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_transfer_diagnose as diag
from physical_transfer_diagnose import task, scoring, q


def expected(truth, estimates, side_ids, first):
    vals = estimates[side_ids]
    if first:
        return np.stack([scoring.gather(truth,ids) for ids in vals.argmax(2)], -1).reshape(32,4,5,-1)
    optimal = vals == vals.max(2,keepdims=True)
    return ((truth[None]*optimal).sum(2)/optimal.sum(2)).transpose(1,2,0).reshape(32,4,5,-1)


def main():
    args = q.arguments()
    record = json.loads((args.out/"diagnosis.json").read_text())
    dev = json.loads((args.out/"transfer.json").read_text())
    assert record["source"] == q.sha(Path(diag.__file__)) and dev["code"] == q.sha(Path(task.__file__))
    root = args.work/args.out.name
    subsets = {g:[i for i, st in enumerate(task.STATES) if st[0]==g] for g in task.SCALES}
    train = {g:diag.load(root/record["job"],record["training"],ids,True) for g,ids in subsets.items()}
    rates = {g:np.stack([y[s==i].mean(0) for i in (0,1)]) for g,(_,y,s) in train.items()}
    xx, _, labels = train["nominal"]
    classifiers = [ExtraTreesClassifier(n_estimators=192,min_samples_leaf=2,max_features=1.,random_state=seed,
                   n_jobs=4).fit(xx["full"],labels) for seed in scoring.SEEDS]
    out = dict(job=os.environ["SLURM_JOB_ID"], source=q.sha(Path(__file__)))
    for g, ids in subsets.items():
        x, truth, true_side = diag.load(root/dev["job"],dev["seeds"],ids,False)
        predicted = np.stack([m.predict(x["full"]) for m in classifiers])
        common_goals = (rates["nominal"].max(1)>0).all(0) & (rates[g].max(1)>0).all(0)
        out[g] = dict(shared_supported_goal_ids=np.where(common_goals)[0].tolist(),
                      maximizer_counts=(rates[g]==rates[g].max(1,keepdims=True)).sum(1).tolist(),
                      max_success=rates[g].max(1).tolist())
        for arm, pick in (("predicted",predicted),("true",true_side[None])):
            key = "mapping_only_full" if arm=="predicted" else "lookup_given_true_side"
            for first in (True,False):
                old = expected(truth,rates["nominal"],pick,first)
                new = expected(truth,rates[g],pick,first)
                effect = q.bootstrap(new-old)
                if first:
                    np.testing.assert_allclose(effect,record[g][key],rtol=0.,atol=1e-10)
                out[g][arm+("_first" if first else "_uniform")] = dict(nominal=q.bootstrap(old),
                    matched=q.bootstrap(new), gain=effect, common_support_gain=q.bootstrap((new-old)[:,:,common_goals]),
                    by_goal_pp=(100*(new-old).mean((0,1,3))).tolist())
            print(g,arm,out[g][arm+"_uniform"]["gain"],out[g][arm+"_uniform"]["common_support_gain"])
    q.dump(args.out/"ties.json",out)


if __name__ == "__main__":
    main()
