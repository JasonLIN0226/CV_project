#!/bin/bash
#SBATCH --job-name=rest-e2
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=12
#SBATCH --mem=14G
#SBATCH --time=00:40:00
#SBATCH --output=runs/physical_restitution_20261213/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
work="$BM_SCRATCH/reproduction/physical_restitution_20261213"
out="$BM_REPO/runs/physical_restitution_20261213"
base="${PUSHT_V4_BUILD:-/projects/work/yang-lab/users/yz12129/CV_project/build}"
mkdir -p "$work"
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
py="$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python"
args=(--work "$work" --out "$out" --base "$base" --workers "$SLURM_CPUS_PER_TASK")
case "${1:?}" in
 smoke) "$py" -m pytest -q -p no:cacheprovider tests/pusht/test_physical_restitution.py
        exec "$py" scripts/evaluate/physical_restitution.py "${args[@]}" --smoke ;;
 collect) exec "$py" scripts/evaluate/physical_restitution.py "${args[@]}" ;;
 score) exec "$py" scripts/evaluate/physical_restitution_score.py "${args[@]}" ;;
 *) exit 2 ;;
esac
