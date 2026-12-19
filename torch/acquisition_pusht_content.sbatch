#!/bin/bash
#SBATCH --job-name=acq-content
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
out="$BM_REPO/runs/acquisition_content_dev_20261212"
case "${1:?}" in
  check) exec python tests/pusht/test_acquisition_content.py -v ;;
  feasibility) exec "$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python" scripts/evaluate/acquisition_pusht_content_assets.py --out "$out" --hub "$BM_HF_HOME/hub" ;;
  validation) exec python scripts/evaluate/acquisition_pusht_content.py --work "$BM_SCRATCH/reproduction" --out "$out" ;;
  *) exit 2 ;;
esac
