"""Verify greedy paths and distinguish early cue loss from subsequent eviction."""
import argparse
from importlib import import_module
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import kernel_push_cues as cues
from scripts.train_scorer import kernel_transfer as transfer, kernel_prior as prior
from scripts.train_scorer import unified_retention as base, unified_tuned as tuned


ROOT = cues.ROOT
CELLS = ("gate/both", "motion/stats", "pusht/clean", "pusht/distractors")


def load_policy(root, cell, seed):
    folder = root / "fits" / cell / str(seed)
    meta = cues.read(folder/"scores.json")
    assert meta["seed"]==seed and meta["actor_seed"]==base.SEEDS[seed] and meta["budget"]==2
    assert base.digest(folder/"policy.pt")==meta["policy"] and base.digest(folder/"records.npz")==meta["records"]
    saved = cues.arrays(folder/"records.npz")
    state = torch.load(folder/"policy.pt",weights_only=True,map_location="cpu")
    if root==tuned.ROOT:
        actor = tuned.Actor(meta["feature_dim"],meta["config"])
    elif root.name=="prior":
        old = cues.read(tuned.ROOT/"fits"/cell/str(seed)/"scores.json")
        actor = prior.make_actor(old,state["enc.landmarks"],meta["config"],meta["length"])
        assert float(state["coefficient"])==.125 and meta["prior"]["policy"]==old["policy"]
    else:
        actor = transfer.reconstruct(state,meta)
    actor.load_state_dict(state,strict=True)
    return actor.eval(),saved


def annotations(cell, data):
    ids = data.eval_ids
    if cell.startswith("gate"):
        timing = data.cue[ids].numpy()
    elif cell.startswith("motion"):
        timing = data.cues[ids].numpy()
    else:
        version = cues.VERSIONS[cell.split("/")[1]]
        archive = Path(os.environ["PUSHT_ARCHIVE_RUNS"])
        names,_,group,q,_ = cues.validation(archive,Path(os.environ["BM_SCRATCH"]),version)
        np.testing.assert_array_equal(q,data.steps[ids].numpy()+5)
        np.testing.assert_array_equal(group,data.groups[ids].numpy())
        path = archive/"matched_targets_20261210/pusht"/version/"validation_marker_frames.json"
        assert base.digest(path)==cues.MARKER_SHA
        info = cues.read(path)
        timing = np.array([info[name] for name in names])[:,[0,-1]]
    assert np.all(timing[:,0]>=0) and np.all(timing[:,1]<data.steps[ids].numpy()+2)
    return timing


@torch.no_grad()
def trace(data, actor, saved):
    def score(r,t,p):
        return actor(data.features(r,t,p),t,p)
    ids = data.eval_ids.numpy()
    np.testing.assert_array_equal(ids, saved["row"])
    np.testing.assert_array_equal(data.groups[data.eval_ids].numpy(), saved["group"])
    np.testing.assert_array_equal(data.steps[data.eval_ids].numpy(), saved["steps"])
    paths = np.full((len(ids),int(saved["steps"].max())+1,data.budget),-1,dtype=np.int64)
    paths[:,0,:] = np.arange(data.budget)
    for n, rows in base.batches(data,data.eval_ids):
        for t,(m,_) in enumerate(base.sampler._walk(score,rows,data.budget,n,None)):
            paths[rows.numpy()-ids[0],t+1] = m.numpy()
    final = paths[np.arange(len(ids)),saved["steps"]]
    np.testing.assert_array_equal(final,saved["kept"])
    return paths


def rates(cell, memory, timing, steps):
    t = np.maximum(timing[:,1]-1,0)
    mid = (t+steps)//2
    def hit(clock):
        x = memory[np.arange(len(t)),clock]
        if cell.startswith("motion"):
            return np.all(x==timing,axis=1)
        return ((x>=timing[:,0,None]) & (x<=timing[:,1,None])).any(1)
    hits = np.stack([hit(clock) for clock in (t,mid,steps)],1)
    assert np.all(hits[:,1:]<=hits[:,:-1])
    return hits


def main():
    cell = CELLS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    env, variant = cell.split("/")
    print("Replaying",cell,flush=True)
    adapter = import_module("scripts.train_scorer.unified_"+env)
    # The feature callback depends on the frozen projections shared across runs.
    # Check every resulting pair against its original run before measuring cues.
    data = adapter.load(variant,17,torch.device("cpu"))
    setting = cues.read(ROOT/"refinement/selection.json")["setting"]
    results = {}
    configs = {"PG":tuned.ROOT, "Direct":ROOT/"transfer", "Initialized":ROOT/"prior"}
    if setting!="incoming":
        configs["Refined"] = ROOT/"refinement"
    for name,root in configs.items():
        results[name] = []
        for seed in base.SEEDS:
            actor,saved = load_policy(root,cell,seed)
            results[name].append(trace(data,actor,saved))
            print("Verified",cell,name,seed,len(saved["kept"]),flush=True)
    timing = annotations(cell,data)
    steps = data.steps[data.eval_ids].numpy()
    labels = {"gate":"any arrow frame", "motion":"both position frames", "pusht":"any marker frame"}
    lines = [f"# Greedy replay of {cell}", "",
             f"The event is keeping {labels[env]}. The first check follows the last informative arrival. "
             "The middle check is halfway through the remaining evictions, rounded down. Percentages average "
             "all evaluation videos and three runs. All final pairs matched the archived outputs before "
             "annotations entered this calculation. Later rates cannot exceed the earlier ones.", "",
             "| Eligible frames | Policy | After cue (%) | Halfway (%) | Final (%) |",
             "|---|---|---:|---:|---:|"]
    for n in ([23,39] if env=="gate" else [None]):
        mask = steps==n if n else np.ones(len(steps),dtype=bool)
        for name,paths in results.items():
            hit = np.stack([rates(cell,p,timing,steps) for p in paths])
            vals = hit[:,mask,:].mean((0,1))*100
            lines.append(f"| {n+2 if n else 'All'} | {name} | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
    out = ROOT/"paths"
    out.mkdir(parents=True,exist_ok=True)
    (out/(cell.replace("/","-")+".md")).write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
