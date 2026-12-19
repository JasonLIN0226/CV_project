#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:06:00
#SBATCH --job-name=slider-dev
#SBATCH --output=runs/physical_qualification_slider_20261212/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
py="$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python"
out="$BM_REPO/runs/physical_qualification_slider_20261212"
work="$BM_SCRATCH/reproduction/physical_qualification_slider_20261212/$SLURM_JOB_ID"
case "$1" in
 inspect)
    "$py" - <<'PY'
import gym_pusht.envs.pusht as m
import inspect
print(inspect.getsource(m.PushTEnv))
PY
    ;;
 check)
    mkdir -p "$work"
    exec "$py" scripts/evaluate/physical_qualification_slider.py --out "$out" --work "$work"
    ;;
 residuals)
    exec "$py" - "$out" <<'PY'
import json
import os
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
src = json.loads((root/"mechanics_26371033.json").read_text())
rows = []
for case in src["pushed"]:
    with np.load(Path(src["scratch"])/"diagnostics"/case["file"]) as data:
        z = data["rail"]
    dt = case["metrics"]["dt"]
    assert len(z) == 1 + case["metrics"]["steps"]
    assert z[-1, 0] == case["metrics"]["end_x"]
    drift = np.diff(z[:, 0]) - dt*z[:-1, 2]
    rows.append(dict(direction=case["direction"], force=case["limit"], end_x=float(z[-1, 0]),
                     velocity_integral=float(dt*z[:-1, 2].sum()), max_abs_speed=float(np.abs(z[:, 2]).max()),
                     cumulative_difference=float(drift.sum()), largest_step_difference=float(np.abs(drift).max())))
job = os.environ["SLURM_JOB_ID"]
with (root/f"position_audit_{job}.json").open("x") as f:
    json.dump(dict(job_id=job, source_job=src["job_id"], records=rows), f, allow_nan=False, indent=2)
for row in rows:
    print(row)
PY
    ;;
 *) exit 2 ;;
esac
