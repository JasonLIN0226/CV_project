#!/bin/bash
#SBATCH --job-name=a6-replay
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:09:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
args=(--scratch "$BM_SCRATCH" --mode "${2:?}")
case "${1:?}" in
  collect) exec "$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python" scripts/prepare_data/acquisition_content_replication.py "${args[@]}" ;;
  encode) exec python scripts/encode/acquisition_content_replication.py "${args[@]}" ;;
  score) exec python scripts/evaluate/acquisition_content_replication.py "${args[@]}" ;;
  manifest) [[ "$2" == validation ]] || exit 2; export A6_BUILD_MANIFEST=1; exec python scripts/evaluate/acquisition_content_replication.py "${args[@]}" ;;
  *) exit 2 ;;
esac
