#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=door-probe
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
work="$BM_SCRATCH/reproduction/door_memory_feasibility"
out="$BM_REPO/runs/door_memory_feasibility_20261210"
mkdir -p "$work" "$out"
if [[ ! -x "$work/env/bin/python" ]]; then
    python -m venv --system-site-packages "$work/env"
fi
py="$work/env/bin/python"
export PIP_CACHE_DIR="$BM_SCRATCH/door-pip-cache" NUMBA_CACHE_DIR="$work/numba-cache"
export PYTHONNOUSERSITE=1 PYNPUT_BACKEND=dummy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -m pip install --disable-pip-version-check --retries 1 --timeout 15 \
    "robosuite==1.5.2" "mujoco==3.3.7"
# The robosuite dependency installs the GUI wheel. CPU nodes have no desktop OpenGL runtime.
if ! "$py" -c 'import cv2' 2>/dev/null; then
    "$py" -m pip install --disable-pip-version-check --no-deps --force-reinstall opencv-python-headless==4.11.0.86
fi
script=scripts/evaluate/door_memory_feasibility.py
MUJOCO_GL=glfw "$py" "$script" --out "$out/physics.json"
if MUJOCO_GL=egl EGL_PLATFORM=surfaceless "$py" -c 'import mujoco as m; r=m.Renderer(m.MjModel.from_xml_string("<mujoco/>"),32,32); r.close()' 2>/dev/null; then
    MUJOCO_GL=egl EGL_PLATFORM=surfaceless "$py" "$script" --rgb --out "$out/camera.json"
else
    mesa="$work/mesa"
    if [[ ! -e "$mesa/lib/libOSMesa.so" ]]; then
        CONDA_PKGS_DIRS="$work/conda-cache" conda create -y -p "$mesa" --override-channels -c conda-forge mesalib=24.3.4
    fi
    LD_LIBRARY_PATH="$mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" LD_PRELOAD="$mesa/lib/libOSMesa.so" \
        MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa "$py" "$script" --rgb --out "$out/camera.json"
fi
"$py" scripts/aggregate_results/door_probe_memory.py "$out"
