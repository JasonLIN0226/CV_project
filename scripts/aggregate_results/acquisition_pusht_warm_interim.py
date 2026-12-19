"""First-seed process and quality checks while full neutral transfer is pending."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty


def summarize(out):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data = {}
    lines = ["# Neutral A6 warm start, first paired seed", "",
             "Interim development readout on frozen world model 17 and selector 113 only. The paired intervals resample 32 families, holding this sole fitted seed fixed. "
             "Cold DP receives fewer total selector updates. The warm DP versus supervised start contrast also includes more training. "
             "The separate crossover provides the equal-compute test.", "",
             "| Variant | Cold DP | Supervised start | Warm DP | Warm − cold DP | Warm DP − start |",
             "|---|---:|---:|---:|---:|---:|"]
    for version in ("v5b", "v5c"):
        p = json.loads((out / version / "warm_17.json").read_text())
        fit = p["fit"]
        if fit["seed"] != 17 or fit["warm"]["seed"] != 113 or fit["refined"]["seed"] != 113:
            raise ValueError("Incompatible seeds")
        groups = np.asarray(p["families"])
        ids = np.stack([np.flatnonzero(groups == group) for group in sorted(set(groups))])
        if ids.shape != (32, 3):
            raise ValueError("Invalid development grid")
        data[version] = dict(gpu=fit["gpu"], prior_gpu=fit["prior"]["gpu"], job=fit["job"])
        for clock in ("terminal", "control"):
            block = p[clock]
            vals = {arm: np.asarray(block["mse"][arm])[ids].mean(axis=(1, 2))[None]
                    for arm in ("cold", "warm", "refined", "masked", "refined_swap", "diversity")}
            if any(v.shape != (1, 32) or not np.isfinite(v).all() for v in vals.values()):
                raise ValueError("Invalid scores")
            data[version][clock] = dict(means={arm: v.mean() for arm, v in vals.items()},
                                        diffs={k: paired(vals["refined"]-v, draws)
                                               for k, v in vals.items() if k != "refined"},
                                        changed_paths=block["cold_path_changes"])
        r = data[version]["terminal"]
        cells = [f"{r['means'][k]:.6f}" for k in ("cold", "warm", "refined")]
        lines.append("| "+version+" | "+" | ".join(cells+[uncertainty(r["diffs"][k]) for k in ("cold", "warm")])+" |")
    lines.extend(["", "The primary development analysis requires all three seed pairs. The archived cold checkpoint on v5c used RTX6000 and the new warm fit used H200. Treat the cold comparison as descriptive. The [separate crossover](../acquisition_crossover_20261212/protocol.md) includes an H200 cold refit. [Design](protocol.md) · [Diagnostics](first_seed.json)", ""])
    (out / "first_seed.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"], data=data), allow_nan=False)+"\n")
    (out / "first_seed.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    summarize(parser.parse_args().out)
