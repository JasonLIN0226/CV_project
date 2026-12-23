#!/bin/bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "/scratch/$USER/CV_project/torch/cluster.sh"
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$PWD:$PWD/src:$BM_REPO/src:$BM_REPO"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
layer=$(mktemp -d "$TMPDIR/gate-pillow.XXXXXXXX")
trap 'rm -rf -- "$layer"' EXIT
python -m pip install --disable-pip-version-check --no-cache-dir --target "$layer" --only-binary=:all: --no-deps --retries 1 --timeout 15 Pillow==10.3.0
export PYTHONPATH="$layer:$PYTHONPATH"
python -c 'import PIL; print("Pillow",PIL.__version__); assert PIL.__version__=="10.3.0"'
exec_mode=${1:-prep}
if [[ $exec_mode == shard ]]; then
    python -m scripts.train_scorer.unified_gate_prepare --shard "$SLURM_ARRAY_TASK_ID"
elif [[ $exec_mode == merge ]]; then
    python -m scripts.train_scorer.unified_gate_prepare --merge
elif [[ $exec_mode == prep ]]; then
    python -m scripts.train_scorer.unified_gate_prepare
else
    python -m scripts.train_scorer.gate_parity_probe
fi
