"""Separate hidden-side inference from mapping the inferred side to a useful action."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_transfer as task
from physical_transfer import q, scoring, fr

ARMS = ("recent", "streaming", "full")


def factual(job):
    seed, i, root, plan = job
    folder = root/str(seed)
    with np.load(folder/f"history-{i}.npz") as z:
        d = dict(z)
    paths = fr.menus(d["rgb"][-1], d["commands"][-1], plan)[0]
    def simulate(seq, render=False):
        env = task.env_for(i, seed)
        try:
            q.restore(env,d,-5)
            if not render:
                env.get_obs = lambda: None
            obs = [env.step(a)[0] for a in d["commands"][-4:]]
            if render:
                assert np.array_equal(np.stack(obs),d["rgb"][-4:])
            env.get_obs = lambda: None
            return q.execute(env,seq,d["pose"][-1,2])
        finally:
            env.close()
    outcomes = np.stack([simulate(p) for p in paths])
    np.testing.assert_allclose(simulate(paths[0], True), outcomes[0], atol=1e-6, rtol=0.)
    _, labels = q.score_turn(outcomes[:,3], outcomes[:,6]!=0, plan)
    np.savez_compressed(folder/f"train-{i}.npz", observed=np.stack([q.pixel_pose(im) for im in d["rgb"]]),
                        commands=d["commands"], paths=paths, success=labels, branches=outcomes)


def load(root, ids, indices, train):
    rows, labels, side = [], [], []
    for seed in ids:
        for i in indices:
            path = root/str(seed)/(f"train-{i}.npz" if train else f"out-{i}.npz")
            with np.load(path) as f:
                y = f["success"] if train else f["success"][int(f["factual"])]
                rows.append(dict(observed=f["observed"], commands=f["commands"]))
                labels.append(y)
            side.append(int(task.STATES[i][1] > 0))
    return {k:task.features(rows,k) for k in ARMS}, np.stack(labels).astype(float), np.array(side)


def train_model(x, success, side):
    rules = {"common": success.mean(0).argmax(0), "lookup": np.stack(
        [success[side==s].mean(0).argmax(0) for s in (0,1)])}
    for arm in ARMS:
        rules[arm] = []
        for seed in scoring.SEEDS:
            params = dict(n_estimators=192, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=4)
            cls = ExtraTreesClassifier(**params).fit(x[arm], side)
            pred = ExtraTreesRegressor(**params).fit(x[arm], success.reshape(len(side),-1))
            rules[arm].append((cls,pred))
    return rules


def evaluate(values, nominal, matched, path):
    x, truth, side = values
    assert truth.shape == (128,16,5)
    data, choices = {}, {}
    def pick(name, ids):
        choices[name] = ids
        data[name] = np.stack([scoring.gather(truth,a) for a in ids],-1).reshape(32,4,5,len(ids))
    for tag, laws in (("old",nominal),("new",matched)):
        pick(tag+"_common", np.broadcast_to(laws["common"],(1,128,5)))
        pick(tag+"_true_side", laws["lookup"][side][None,:,:])
        for k in ARMS:
            labels = np.stack([model.predict(x[k]) for model,_ in laws[k]])
            data[tag+"_classification_"+k] = (labels==side).T.reshape(32,4,3).astype(float)
            ids = np.stack([model.predict(x[k]).reshape(128,16,5).argmax(1) for _,model in laws[k]])
            pick(tag+"_direct_"+k,ids)
            for tag2, table in (("old",nominal),("new",matched)):
                pick(tag+"_classification_"+tag2+"_lookup_"+k,table["lookup"][labels])
    np.savez_compressed(path,**choices)
    data["lookup_given_true_side"] = data["new_true_side"]-data["old_true_side"]
    for arm in ARMS:
        data["direct_effect_"+arm] = data["new_direct_"+arm]-data["old_direct_"+arm]
        data["mapping_only_"+arm] = data["old_classification_new_lookup_"+arm]-data["old_classification_old_lookup_"+arm]
        data["classifier_only_"+arm] = data["new_classification_new_lookup_"+arm]-data["old_classification_new_lookup_"+arm]
    data["matched_full_recent"] = data["new_direct_full"]-data["new_direct_recent"]
    data["matched_full_streaming"] = data["new_direct_full"]-data["new_direct_streaming"]
    return {k:q.bootstrap(v) for k,v in data.items()}


def main():
    args = q.arguments()
    start = time.perf_counter()
    source = json.loads((args.out/"transfer.json").read_text())
    assert source["code"] == q.sha(Path(task.__file__)) and source["job"] == "26495295"
    assert source["states"] == [list(s) for s in task.STATES]
    job = os.environ["SLURM_JOB_ID"]
    root = args.work/args.out.name/job
    root.mkdir(parents=True,exist_ok=False)
    plan = json.loads((args.out.parent/"physical_qualification_20261212/plan.json").read_text())
    library = q.natural.probe_pool(json.loads((args.base/"pusht_cog_probe_library_v3.json").read_text()))
    seeds, rejected, first = [], [], 2026941000
    with mp.get_context("fork").Pool(args.workers) as pool:
        while len(seeds) < 64:
            ids = range(first,first+min(args.workers,64-len(seeds)))
            assert ids.stop < 2026942000
            ok = pool.map(task.collect,[(s,library,root) for s in ids])
            for s, keep in zip(ids,ok):
                (seeds if keep else rejected).append(s)
            first = ids.stop
            print("train",len(seeds),"rejected",len(rejected))
        assert not set(seeds).intersection(source["seeds"])
        record = dict(job=job, training=seeds, rejected=rejected, dev_job=source["job"],
                      protocol=q.sha(args.out/"diagnosis_plan.md"), source=q.sha(Path(__file__)))
        q.dump(args.out/"support.json",record)
        jobs = [(s,i,root,plan) for s in seeds for i in range(12)]
        for i,_ in enumerate(pool.imap(factual,jobs),1):
            if i%128 == 0:
                print("train branches",i,len(jobs))
    subsets = {g:[i for i, st in enumerate(task.STATES) if st[0]==g] for g in task.SCALES}
    laws = {g:train_model(*load(root,seeds,indices,True)) for g,indices in subsets.items()}
    dev_root = args.work/args.out.name/source["job"]
    for g,indices in subsets.items():
        rows = load(dev_root,source["seeds"],indices,False)
        record[g] = evaluate(rows, laws["nominal"],laws[g],root/f"choices-{g}.npz")
        print(g,record[g]["mapping_only_full"],record[g]["matched_full_recent"])
    record["seconds"] = time.perf_counter()-start
    q.dump(args.out/"diagnosis.json",record)


if __name__ == "__main__":
    main()
