#!/bin/bash
#SBATCH --job-name=mem-opt-gpu
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
case "$SLURM_JOB_PARTITION" in
    rtx6000*|b200*) export BM_CONDA_ENV="${BM_RTX_CONDA_ENV:-/scratch/$USER/miniconda3/envs/autoeval}" ;;
esac
echo "Accelerator partition $SLURM_JOB_PARTITION on $SLURMD_NODENAME"
bash torch/optimization_pusht.sbatch "$@"
