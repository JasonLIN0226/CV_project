"""Cache frozen-reader position MSE at each earlier decision clock on the fit split."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import fresh, frozen
from bounded_memory.methods.deletion_cost import motion_v2 as dc


def earlier_tables(assets, ep):
    """Strict upper triangles, concatenated in clock order, each in row-major pair order."""
    blocks = []
    for clock in range(6, ep["rec"]["query"]):
        table = dc.pair_table(assets, ep, clock=clock)
        i, j = np.triu_indices(clock - 3, 1)
        blocks.append(table[:, i, j].mean(0).astype(np.float32))
    values = np.concatenate(blocks) if blocks else np.empty(0, np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"invalid per-step prediction losses for {ep['rec']['id']}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard outside grid")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    cfg = runs.load_config(ROOT / "configs/motion_v2/stats_risk.yaml")
    assets = frozen.load(frozen.Paths.from_config(cfg["assets"]), "cpu")
    root = cfg["fresh"]["root"]
    indices = range(args.shard, cfg["fresh"]["fit_pairs"], args.shards)
    recs = [r for r in fresh.records(root) if r["scene_index"] in indices]
    if len(recs) != 2 * len(indices):
        raise ValueError("incomplete training shard")
    args.out.mkdir(parents=True, exist_ok=True)
    for count, rec in enumerate(recs, 1):
        target = args.out / (rec["id"] + ".npy")
        if not target.exists():
            ep = fresh.episode(assets, root, rec)
            values = earlier_tables(assets, ep)
            temp = target.with_suffix(f".{os.getpid()}.tmp")
            with temp.open("wb") as f:
                np.save(f, values, allow_pickle=False)
            temp.replace(target)
        if count % 8 == 0 or count == len(recs):
            print(f"shard {args.shard}: {count}/{len(recs)} fit episodes", flush=True)


if __name__ == "__main__":
    main()
