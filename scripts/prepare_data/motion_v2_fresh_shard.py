"""Fresh Motion v2 scenes in shards: scenes, I-JEPA features and all-pairs loss tables (for motion_v2_exact).

    python scripts/prepare_data/motion_v2_fresh_shard.py --config configs/motion_v2/exact_risk.yaml --stage generate
    python scripts/prepare_data/motion_v2_fresh_shard.py --config configs/motion_v2/exact_risk.yaml --stage encode \\
        --shard 0 --shards 6 --device cuda

generate   writes every scene pair the config names (fit, dev, holdout, check, extra fit) with
           environments/motion_v2/fresh.generate. CPU only; run it once, before the shards.
encode     for the scene pairs with scene_index % shards == shard: raw I-JEPA features with the frozen recipe
           (fresh.encode) and the reader-mean loss table of every legal memory pair
           (methods/deletion_cost/motion_v2.pair_table). Finished files are kept, so a rerun continues.

Shards write disjoint files; features/index.json is rewritten complete by the training script. Readers,
decoder and normalisation are only read; registered validation is not read.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from bounded_memory import runs  # noqa: E402
from bounded_memory.environments.motion_v2 import fresh  # noqa: E402


def total_pairs(config):
    extra = config["exact_risk"]
    return (max(r.stop for r in fresh.ranges(config["fresh"]).values())
            + int(extra["check_pairs"]) + int(extra["extra_fit_pairs"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--stage", required=True, choices=("generate", "encode"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.environ.setdefault("BM_REPO", str(runs.REPO))
    config = runs.load_config(args.config)
    root, pairs = config["fresh"]["root"], total_pairs(config)
    if args.stage == "generate":
        records = fresh.generate(root, pairs, log=lambda m: print(m, flush=True))
        print(json.dumps({"root": root, "pairs": pairs, "episodes": len(records)}), flush=True)
        return
    import torch
    from bounded_memory.environments.motion_v2 import frozen
    from bounded_memory.methods.deletion_cost import motion_v2 as scorer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    paths = frozen.Paths.from_config(config["assets"])
    frozen.verify(paths, ["ordinary"])
    assets = frozen.load(paths, args.device)
    # The frozen recipe names the cache folder of the account that froze it. Read the same revision from this
    # account's Hugging Face cache (HF_HOME) instead; fresh.encode still checks the resolved revision.
    assets.config["encoder"] = dict(assets.config["encoder"], cache_dir=None)
    records = fresh.records(root)
    if len(records) != 2 * pairs:
        raise SystemExit(f"{len(records)} episodes written, {2 * pairs} expected: run --stage generate first")
    mine = [r for r in records if r["scene_index"] % args.shards == args.shard]
    fresh.encode(assets, root, mine, args.device, log=lambda m: print(m, flush=True))
    folder = Path(config["fresh"]["tables"])
    folder.mkdir(parents=True, exist_ok=True)
    started, built = time.time(), 0
    for i, rec in enumerate(mine):
        path, n = folder / f"{rec['id']}.npy", rec["query"] - 3
        if path.exists() and np.load(path, mmap_mode="r").shape == (2, n, n):
            continue
        tmp = folder / f"{rec['id']}.shard{args.shard}.tmp.npy"
        np.save(tmp, scorer.pair_table(assets, fresh.episode(assets, root, rec)))
        os.replace(tmp, path)
        built += 1
        if built % 100 == 0:
            print(f"tables {i + 1}/{len(mine)} ({built} new), {time.time() - started:.0f}s", flush=True)
    print(json.dumps({"shard": args.shard, "shards": args.shards, "episodes": len(mine), "tables_built": built,
                      "seconds": round(time.time() - started)}), flush=True)


if __name__ == "__main__":
    main()
