"""Read-only simulator and encoder availability audit. Never constructs an environment."""
import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from scripts.train_scorer.optimization_pusht_warm import digest, write_json


def deny_data(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if "evaluation_only" in p.parts or "observations" in p.parts or p.name in {"observation_index.json", "validation.pt"}:
            raise PermissionError("Asset check cannot open trajectory data")


def run(args):
    sys.addaudithook(deny_data)
    from bounded_memory.environments.pusht import prepare_pusht_cog_marker_v5c_data as G
    from bounded_memory.environments.pusht import probe_pusht_cog_features as E
    config = json.loads((args.out / "design.json").read_text())
    proposal = config["proposed_fresh_block"]
    if proposal["enabled"] or config["status"] != "development_only":
        raise ValueError("No fresh family access")
    start, stop = proposal["start"], proposal["start"] + proposal["candidates"]
    if any(start < s+1000 and s < stop for s in G.SPLIT_BASE_SEEDS.values()):
        raise ValueError("Overlap with an existing generator block")
    packages = {}
    for name in ("numpy", "gym-pusht", "gymnasium", "pygame", "pymunk", "shapely",
                 "opencv-python-headless", "torch", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    checks = {}
    try:
        import gymnasium
        import gym_pusht
        import gym_pusht.envs.pusht
        checks["simulator"] = str(gymnasium.spec("gym_pusht/PushT-v0").entry_point)
    except Exception as exc:
        checks["simulator_error"] = str(exc)
    try:
        from transformers import IJepaModel
        from bounded_memory.predictors.phase1.encoders import checkpoint_components
        _, _, revision, _ = checkpoint_components(dict(E.ENCODER, cache_dir=str(args.hub)))
        checks["encoder_revision"] = revision
    except Exception as exc:
        checks["encoder_error"] = str(exc)
    directory = args.hub / ("models--"+E.ENCODER["repository"].replace("/", "--")) / "snapshots" / E.ENCODER["revision"]
    weights = {p.name: p.stat().st_size for p in directory.glob("*") if p.suffix in (".safetensors", ".bin") and p.is_file()}
    log = dict(job=os.environ["SLURM_JOB_ID"], design=digest(args.out / "design.json"),
               generator=digest(Path(G.__file__)), simulator=digest(Path(G.cue.__file__)),
               encoder=E.ENCODER, assets=weights, checks=checks, packages=packages,
               split_bases=G.SPLIT_BASE_SEEDS, proposed_range=[start, stop-1],
               fresh_candidates_generated=0, trajectories_opened=0,
               imports_and_assets_ok=("simulator" in checks and checks.get("encoder_revision") == E.ENCODER["revision"] and bool(weights)))
    write_json(args.out / f"assets_{log['job']}.json", log)
    print(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for p in ("out", "hub"):
        parser.add_argument("--"+p, type=Path, required=True)
    run(parser.parse_args())
