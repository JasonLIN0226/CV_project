"""Apply the selected sampled backward actor unchanged to the three video environments."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.train_scorer import backward_actor as bw, kernel_actor as ka
from scripts.train_scorer import unified_fetch, unified_retention as base, unified_tuned as tuned


ROOT = ka.ROOT.parent / "transfer"
CELLS = tuned.CELLS[:4]


class Chunked(ka.Transformed):
    def __init__(self, data, encoder):
        super().__init__(data, encoder)
        self.cost = self.chunked_cost

    def chunked_cost(self, rows, t, kept):
        return torch.cat([self.raw.cost(r, c, m) for r, c, m in
                          zip(rows.split(2048), t.split(2048), kept.split(2048), strict=True)])

    def features(self, rows, t, pool):
        return torch.cat([super(Chunked, self).features(r,c,p) for r,c,p in
                          zip(rows.split(4096), t.split(4096), pool.split(4096), strict=True)])


def lock(adapter):
    path = ka.ROOT/"selection.json"
    info = json.loads(path.read_text())
    files = (ka.__file__,bw.__file__,unified_fetch.__file__,base.__file__,tuned.__file__,
             base.sampler.__file__,ka.ROOT/"protocol.md")
    assert info["sources"] == {Path(f).name:base.digest(f) for f in files}
    assert info["config"] == ka.CONFIGS[info["index"]]
    sources = {Path(f).name:base.digest(f) for f in (*files[:-1], __file__,adapter.__file__,ROOT/"protocol.md")}
    sources["kernel_protocol.md"] = info["sources"]["protocol.md"]
    return info["config"], base.digest(path), sources


def reconstruct(state, meta):
    enc = ka.Encoder(state["encoder.landmarks"],meta["config"]["scale"])
    actor = ka.Actor(enc,bw.Policy(meta["feature_dim"],meta["length"],meta["config"]["extra"],meta["actor_seed"]))
    actor.load_state_dict(state, strict=True)
    return actor.eval()


@torch.no_grad()
def run(cell, seed):
    env, variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_" + env)
    config, selection, sources = lock(adapter)
    out = ROOT/"fits"/cell/str(seed)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    print("Loading", cell, seed, config, flush=True)
    data = adapter.load(variant,seed,torch.device("cpu"))
    ids = data.train_ids
    assert data.budget == 2 and not torch.isin(data.groups[ids],data.groups[data.eval_ids]).any()
    start = perf_counter()
    actor_seed = base.SEEDS[seed]
    points = ka.anchors(data,ids,actor_seed)
    encoder = ka.Encoder(points,config["scale"])
    print("Data", len(ids), points.shape, data.steps[ids].unique().tolist(), float(encoder.scale), flush=True)
    policy,_,meta = bw.fit(Chunked(data,encoder),ids,seed,config)
    actor = ka.Actor(encoder,policy)
    meta.update(name="kernel",seconds=perf_counter()-start,env=env,variant=variant,sources=sources,
                parameters=sum(v.numel() for v in actor.buffers()),input_dim=points.size(-1),
                length=int(data.steps[ids].max()),selection=selection,epochs=config["passes"],paths=16,
                device="cpu",ntrain=len(ids),neval=len(data.eval_ids),torch=torch.__version__,
                world_sha256=getattr(data,"world_sha256",None),smoke=False,peak_bytes=meta["peak_rss_kb"]*1024)
    def score(rows,t,pool):
        return actor(data.features(rows,t,pool),t,pool)
    tuned.evaluate(data,out,actor,score,meta)
    if env == "gate":
        replay_gate(adapter,seed,meta,out)


def replay_gate(adapter,seed,meta,out):
    work = adapter.paths()[1]
    reference = json.loads((work/"reference.json").read_text())
    assets = adapter._assets(torch.device("cpu"))
    assert reference["holdout"] == base.digest(work/"manifest.json")
    assert reference["adapter"] == meta["sources"]["unified_gate.py"]
    assert reference["seeds"][str(seed)]["predictor"] == assets.predictor_sha256[seed]
    data = adapter.Gate(assets, seed, adapter._holdout(assets, tuple(adapter.SPLITS)))
    actor = reconstruct(torch.load(out/"policy.pt",map_location="cpu",weights_only=True),meta)
    assert meta["policy"] == base.digest(out/"policy.pt")
    meta.update(variant="both",training_variant="validation",evaluation_job=os.getenv("SLURM_JOB_ID"),
                validation_records=meta["records"],holdout=reference["holdout"],neval=len(data.eval_ids))
    tuned.evaluate(data, ROOT/"fits/gate/both"/str(seed),actor,
                   lambda r,t,p:actor(data.features(r,t,p),t,p),meta,out/"policy.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell",choices=CELLS)
    args = parser.parse_args()
    run(args.cell,list(base.SEEDS)[int(os.environ["SLURM_ARRAY_TASK_ID"])])
