"""Read-only, post-fit intervention on the frozen crossed A6 study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.evaluate import acquisition_pusht as diagnostic
from scripts.evaluate import acquisition_pusht_content as checks
from scripts.train_scorer import acquisition_pusht as A


def bootstrap(rows):
    draws = np.random.default_rng(6121729).integers(0,32,(20000,32))
    def paired(x):
        family = x.reshape(3, 32, 3, 2).mean((0,2,3))
        return [family.mean(),*np.quantile(family[draws].mean(1),[.025,.975])]
    report = {}
    for clock in ("terminal","control"):
        report[clock] = {}
        for model in ("orig","fixed","obs","imit"):
            data = {k:np.stack([fit[clock][model][k] for fit in rows]) for k in ("masked","two","one","two_swap","one_swap")}
            for a,b in (("one","two"),("one","masked"),("two","masked"),("one","one_swap"),("two","two_swap")):
                data[a+"-"+b] = data[a]-data[b]
            report[clock][model] = {k:paired(v) for k,v in data.items()}
    return report


@torch.no_grad()
def run(work, out, source, version):
    root = work/"acquisition_pusht_20261212"/version
    groups = json.loads((root/"groups.json").read_text())
    val = A.load(root/"validation.pt","cpu")
    b = A.load(root/"bases.pt","cpu")
    ids, donors = checks.sibling_indices(groups)
    cue, marks, _, _ = diagnostic.pair_eval_inputs(source,version,groups,val,b)
    assert ids.shape == (32,3)
    rows = torch.arange(96)
    all_results = []
    for seed in A.SEEDS:
        fit = json.loads((out/f"{version}-{seed}.json").read_text())
        assert fit["groups"] == groups and seed == fit["seed"]
        prior = root / f"reader_{seed}"
        assert A.sha(prior/"reader.pt") == json.loads((prior/"fit.json").read_text())["checkpoint_sha256"]["reader.pt"]
        ck = A.load(prior/"reader.pt","cpu")
        base = A.Reader()
        base.load_state_dict(ck["recent"])
        base.eval()
        item = dict(seed=seed)
        for name in ("orig","fixed","obs","imit"):
            adapter = A.Reader(True)
            if name == "orig":
                adapter.load_state_dict(ck["full"])
            else:
                path = work / out.name / f"{version}-{seed}" / fit["job"] / (name+".pt")
                assert A.sha(path) == fit["training"][name]["sha256"]
                adapter.load_state_dict(A.load(path,"cpu"))
            adapter.eval()
            for clock in ("terminal","control"):
                d = diagnostic.view(val, clock=="control")
                q = d["q"]
                ctx = A.context(d,rows,q)
                checks.verify_inputs(d,ctx,donors)
                recent = base(ctx)
                def loss(pair, mask, who=rows):
                    pred = recent + adapter(ctx, A.slots(d,who,q,pair,mask),mask)
                    return (pred @ b["basis"].T+b["offset"]-d["target"]).square().mean(-1)
                scores = {"masked":loss(*A.slot_indices(q,"empty"))}
                expected = fit[clock]["errors"][name+"_empty"]
                torch.testing.assert_close(scores["masked"],torch.as_tensor(expected),atol=1.e-6,rtol=0.)
                assert (q - A.R > marks.max(1).values).all()
                for tag,pair in (("two",cue),("one",torch.stack([cue[:,0],q-A.R],1))):
                    valid = torch.ones_like(pair,dtype=torch.bool)
                    scores[tag] = loss(pair,valid)
                    scores[tag+"_swap"] = torch.stack([loss(pair,valid,src) for src in donors]).mean(0)
                item.setdefault(clock,{})[name] = {k:v[ids].tolist() for k,v in scores.items()}
        all_results.append(item)
    return dict(groups=ids.tolist(), per_seed=all_results, estimates=bootstrap(all_results))


if __name__ == "__main__":
    work, out, source = map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    stats = dict(job=os.environ["SLURM_JOB_ID"], source=A.sha(Path(__file__)), protocol=A.sha(out/"content_plan.md"))
    for version in ("v5b","v5c"):
        stats[version] = run(work,out,source,version)
        print(version, stats[version]["estimates"]["terminal"]["obs"])
    with (out/"content.json").open("x") as f:
        json.dump(stats,f,allow_nan=False)
