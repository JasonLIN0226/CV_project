"""Compute the full-history forecast target with the frozen readers. Only fit episodes get imitation tables."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import episodes, fresh, frozen
from bounded_memory.methods.deletion_cost import motion_v2 as dc
from bounded_memory.methods.pacc.gate import _teacher


@torch.inference_mode()
def full_target(assets, episode):
    view = episodes.adapt(episode)
    targets = []
    for reader in assets.models:
        forecast = _teacher(reader, [view], [view.q], assets.device).cpu().numpy()
        targets.append(assets.decoder.predict(forecast.reshape(2, -1)).reshape(2, 2))
    return np.asarray(targets, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/motion_v2/stats_risk.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard index outside the requested grid")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    cfg = runs.load_config(args.config)
    paths = frozen.Paths.from_config(cfg["assets"])
    assets = frozen.load(paths, "cpu")
    fit = range(cfg["fresh"]["fit_pairs"])
    check = range(*cfg["exact_risk"]["check2"])
    root = cfg["fresh"]["root"]
    folder = args.out / "fit_tables"
    folder.mkdir(parents=True, exist_ok=True)
    ids, families, teacher_error = [], [], []
    fit_count = 0
    for rec in fresh.records(root):
        index = rec["scene_index"]
        if index % args.shards != args.shard or (index not in fit and index not in check):
            continue
        ep = fresh.episode(assets, root, rec)
        target = full_target(assets, ep)
        if index in fit:
            table = dc.pair_table(assets, ep, reader_targets=target)
            upper = np.triu_indices(table.shape[1], 1)
            if not np.isfinite(table[:, upper[0], upper[1]]).all():
                raise ValueError(f"invalid imitation table for {rec['id']}")
            with (folder / (rec["id"] + ".tmp")).open("wb") as stream:
                np.save(stream, table)
            (folder / (rec["id"] + ".tmp")).replace(folder / (rec["id"] + ".npy"))
            fit_count += 1
            if fit_count % 64 == 0:
                print(f"shard {args.shard}: {fit_count} fit tables", flush=True)
        else:
            truth = ep["meta"]["states"][rec["query"] + episodes.HORIZONS]
            teacher_error.append(np.square(target - truth).mean(axis=-1))
            ids.append(rec["id"])
            families.append(rec["pair"])
    if fit_count != 2 * len(fit[args.shard::args.shards]) or len(ids) != 2 * sum(
        i % args.shards == args.shard for i in check
    ):
        raise ValueError("missing fit or check2 episodes")
    np.savez_compressed(args.out / f"full_teacher_{args.shard}.npz", ids=ids, pairs=families,
                        losses=np.asarray(teacher_error))
    print(f"completed shard {args.shard}: {fit_count} fit and {len(ids)} check2 episodes", flush=True)


if __name__ == "__main__":
    main()
