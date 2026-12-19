#!/bin/bash
#SBATCH --job-name=space-pusht
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/build/space_dependencies/space-5a073bc.zip/src:$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS=1
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
out="$BM_REPO/runs/space_pusht_20261212"
args=(--data-root "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211" --out "$out" --artifacts "$BM_SCRATCH/reproduction/space_pusht_20261212")
case "$1" in
 preflight) exec python scripts/evaluate/space_pusht_check.py "${args[@]}" ;;
 test) exec python tests/pusht/test_space_pusht.py -v ;;
 fit) exec python scripts/evaluate/space_pusht.py "${args[@]}" --version "${versions[i%2]}" --reader "${seeds[i/2]}" ;;
 first) exec python scripts/aggregate_results/space_pusht.py --out "$out" --readers 17 --name first ;;
 all) exec python scripts/aggregate_results/space_pusht.py --out "$out" --readers 17 29 43 --name all ;;
 *) exit 2 ;;
esac
