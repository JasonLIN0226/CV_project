#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_XET=1
work="$BM_SCRATCH/reproduction/independent_lewm_20261212"
export PYTHONPATH="$work/private_packages:$BM_REPO:$BM_REPO/src"
python -c 'import h5py,zstandard; print(h5py.__version__, zstandard.__version__)' || python -m pip install --target "$work/private_packages" --no-deps --no-cache-dir --only-binary=:all: h5py zstandard
exec python scripts/prepare_data/independent_lewm_stats.py
