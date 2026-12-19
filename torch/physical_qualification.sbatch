#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --job-name=v4-physical
#SBATCH --output=runs/physical_qualification_20261212/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
work="$BM_SCRATCH/reproduction/physical_qualification_20261212"
out="$BM_REPO/runs/physical_qualification_20261212"
base="${PUSHT_V4_BUILD:-/projects/work/yang-lab/users/yz12129/CV_project/build}"
mkdir -p "$work" "$out"
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export PIP_CACHE_DIR="$work/pip-cache"
py="$work/env/bin/python"
if [[ $1 == setup ]]; then
    "$BM_CONDA_ENV/bin/python" -m venv --system-site-packages "$work/env"
    cat "$base/pusht-cog-v4-20261107/protocol_frozen_before_collection.json"
    "$py" -m pip install --disable-pip-version-check --retries 2 --timeout 50 --no-deps gym-pusht==0.1.8
    "$py" -m pip install --disable-pip-version-check --retries 2 --timeout 50 numpy==1.26.4 gymnasium==1.4.0 pygame==2.6.1 pymunk==6.11.1 shapely==2.2.0 opencv-python-headless==4.11.0.86 scikit-learn==1.7.2 pytest==7.4.4
    "$py" -c 'import gym_pusht, sklearn, cv2, torch, gym_pusht.envs.pusht as m, inspect; print(torch.__version__, inspect.getsource(m.PushTEnv.step))'
    "$py" - "$base" <<'PY'
import sys, numpy as np, pathlib
import pusht_cog_cue as cue
base=pathlib.Path(sys.argv[1])/"pusht-cog-v4-20261107"
env=cue.make_env(cue.COG_CLASSES["left"])
env.reset(seed=1)
env.close()
image=np.load(base/"observations/cog_train_000_s0.npz")["rgb"][0]
rgb,freq=np.unique(image.reshape(-1,3),axis=0,return_counts=True)
print(sorted(zip(freq.tolist(),rgb.tolist()),reverse=True)[:20])
PY
    exit
fi
args=(--work "$work" --out "$out" --base "$base" --workers "$SLURM_CPUS_PER_TASK")
case "$1" in
 test) exec "$py" -m pytest -q tests/pusht/test_physical_qualification.py ;;
 collect) exec "$py" scripts/evaluate/physical_qualification.py "${args[@]}" "${@:2}" ;;
 score) exec "$py" scripts/evaluate/physical_qualification_score.py "${args[@]}" "${@:2}" ;;
 controls) exec "$py" scripts/evaluate/physical_qualification_controls.py "${args[@]}" "${@:2}" ;;
 multi) exec "$py" scripts/evaluate/physical_qualification_multi.py "${args[@]}" "${@:2}" ;;
 score-multi) exec "$py" scripts/evaluate/physical_qualification_multi_score.py "${args[@]}" "${@:2}" ;;
 marginal) exec "$py" scripts/evaluate/physical_qualification_marginal.py "${args[@]}" ;;
 sensitivity) exec "$py" scripts/evaluate/physical_qualification_sensitivity.py "${args[@]}" ;;
 stations) exec "$py" scripts/evaluate/physical_qualification_stations.py "${args[@]}" ;;
 audit) exec "$py" scripts/evaluate/physical_qualification_audit.py "${args[@]}" ;;
 verify) exec "$py" scripts/evaluate/physical_qualification_verify.py "${args[@]}" ;;
 *) exit 2 ;;
esac
