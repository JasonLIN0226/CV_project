#!/usr/bin/env bash
# Use RMBENCH_BUILD_ONLY=1 for compilation in a CPU allocation. GPU jobs also test rendering.
# In subsequent jobs source "$work/env/activate_rmbench.sh" before invoking the evaluator.
set -euo pipefail
umask 077
die() { printf 'RMBench installer: %s\n' "$*" >&2; exit 1; }
[[ $# == 1 && -n ${SLURM_JOB_ID:-} ]] || die 'Run in a Slurm job with a scratch work directory'
[[ $(uname -sm) == 'Linux x86_64' ]] || die 'Linux x86_64 required'
export RMBENCH_BUILD_ONLY="${RMBENCH_BUILD_ONLY:-0}"
if [[ "$RMBENCH_BUILD_ONLY" != 1 ]]; then
    nvidia-smi -L || die 'No visible GPU'
fi
work=$(realpath -e -- "$1")
scratch=$(realpath -e -- "/scratch/$USER")
[[ "$work" == "$scratch/"* && -O "$work" ]] || die "Expected a private work directory under $scratch"
root="$work/RMBench"
envdir="$work/env"
base=${RMBENCH_PYTHON:-/scratch/$USER/miniconda3/envs/lerobot/bin/python3.10}
[[ -x "$base" && -f "$root/script/_install.sh" && -f "$root/policy/Mem-0/deploy_policy.py" ]] || die 'Missing base Python or staged RMBench tree'
cd "$work"
for dir in "$envdir" "$work/rm-build" "$work/rm-cache" "$work/rm-home" "$work/rm-receipts"; do
    [[ ! -L "$dir" ]] || die "Will not use a symlink as installer directory: $dir"
done
mkdir -p rm-build rm-cache rm-home rm-receipts
exec 9>rm-build/installer.lock
flock -n 9 || die 'Another installation is active'
receipt="$work/rm-receipts/$SLURM_JOB_ID"
mkdir -p "$receipt" rm-build/tmp rm-cache/downloads
trap 'echo "RMBench build failed at line $LINENO" >&2' ERR
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV PYTHONUSERBASE PIP_PREFIX PIP_TARGET PIP_ROOT PIP_USER PIP_CONSTRAINT PIP_EXTRA_INDEX_URL
export HOME="$work/rm-home" XDG_CACHE_HOME="$work/rm-cache" TMPDIR="$work/rm-build/tmp"
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
export MAX_JOBS=${MAX_JOBS:-4} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-'8.9;9.0'}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$RMBENCH_BUILD_ONLY" != 1 && -x "$envdir/bin/python" && -f "$envdir/activate_rmbench.sh" ]] &&
        compgen -G "$work/rm-receipts/*/compiled" >/dev/null; then
    source "$envdir/activate_rmbench.sh"
    py="$envdir/bin/python"
    "$py" -m pip check
    "$py" -m pip freeze --all > "$receipt/freeze.txt"
    echo "Reusing compiled environment for GPU verification"
else
"$base" -IB -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if [[ ! -e "$envdir" ]]; then
    mkdir "$envdir"
    printf '%s\n' "$base" > "$envdir/.rmbench-base"
fi
[[ -f "$envdir/.rmbench-base" && $(cat "$envdir/.rmbench-base") == "$base" ]] || die 'Refusing to repurpose a pre-existing environment'
if [[ ! -x "$envdir/bin/python" || ! -f "$envdir/bin/pip" ]]; then
    "$base" -IB -m venv "$envdir"
fi
export PIP_REQUIRE_VIRTUALENV=1
py="$envdir/bin/python"
"$py" -IB - "$envdir" <<'PY'
import site, sys
from pathlib import Path
assert Path(sys.prefix).resolve() == Path(sys.argv[1]) and sys.prefix != sys.base_prefix
assert not site.ENABLE_USER_SITE
PY
fetch() {
    local url="$1" dest="$2" digest="${3:-}"
    if [[ ! -s "$dest" ]]; then
        curl -fsSL --retry 4 --retry-delay 3 --connect-timeout 30 --max-time 900 "$url" -o "$dest.part" || return 1
        mv "$dest.part" "$dest"
    fi
    if [[ -n "$digest" ]]; then
        printf '%s  %s\n' "$digest" "$dest" | sha256sum -c -
    fi
    sha256sum "$dest" >> "$receipt/downloads.sha256"
}
downloads="$work/rm-cache/downloads"
cuda=${CUDA_HOME:-}
if [[ -z "$cuda" ]] && command -v nvcc >/dev/null; then
    cuda=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
fi
if [[ ! -x "$cuda/bin/nvcc" || -z "$cuda" ]] || ! "$cuda/bin/nvcc" --version | grep -q 'release 12\.'; then
    cuda="$work/rm-build/cuda-12.4"
    mkdir -p "$cuda"
    # NVIDIA redistrib_12.4.1.json, linux-x86_64. Other CUDA headers come from the Torch wheels.
    component() {
        local file="$1-linux-x86_64-$2-archive.tar.xz"
        fetch "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$file" "$downloads/$file" "$3"
        tar --no-same-owner --strip-components=1 -xf "$downloads/$file" -C "$cuda"
    }
    component cuda_nvcc 12.4.131 7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681
    component cuda_cudart 12.4.127 0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f
    component cuda_cccl 12.4.127 e1636f27a142d24e73dfd831c54bbf5575b498fd5900648d7372fae46f824fdf
fi
{
    printf 'export RMBENCH_WORK=%q CUDA_HOME=%q\n' "$work" "$cuda"
    cat <<'ACTIVATE'
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE
export VIRTUAL_ENV="$RMBENCH_WORK/env" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$RMBENCH_WORK/rm-home" XDG_CACHE_HOME="$RMBENCH_WORK/rm-cache"
export TMPDIR="$RMBENCH_WORK/rm-build/tmp" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -e "$RMBENCH_WORK/graphics/lib/libGL.so.1" ]]; then
    export LD_LIBRARY_PATH="$RMBENCH_WORK/graphics/lib:$LD_LIBRARY_PATH"
fi
if [[ -x "$RMBENCH_WORK/gcc/bin/x86_64-conda-linux-gnu-g++" ]]; then
    export CC="$RMBENCH_WORK/gcc/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$RMBENCH_WORK/gcc/bin/x86_64-conda-linux-gnu-g++"
    export CUDAHOSTCXX="$CXX" PATH="$RMBENCH_WORK/gcc/bin:$PATH"
fi
ACTIVATE
} > "$envdir/activate_rmbench.sh"
source "$envdir/activate_rmbench.sh"
sha256sum "$root/script/_install.sh" "$root/script/requirements.txt" "$root/policy/Mem-0/requirements.txt" > "$receipt/upstream.sha256"
if [[ -d "$CUDA_HOME/include/cub" ]]; then export CUB_HOME="$CUDA_HOME/include"; fi
nvcc --version | tee "$receipt/nvcc.txt"
"${CXX:-g++}" --version | sed -n '1p'
pip_install() { "$py" -m pip install --no-input "$@"; }
pip_install 'pip==24.3.1' 'setuptools==69.5.1' 'setuptools_scm==8.1.0' 'wheel==0.45.1' \
    'packaging==24.2' 'ninja==1.11.1.4' 'cmake==3.31.6' 'numpy==1.26.4' 'Cython==3.0.12' psutil
# Mem-0's inference section upgrades the simulator's torch and Hugging Face pins.
torch_stack=('torch==2.6.0' 'torchvision==0.21.0' 'torchaudio==2.6.0')
pip_install "${torch_stack[@]}" --index-url https://download.pytorch.org/whl/cu124 || pip_install "${torch_stack[@]}"
"$py" - <<'PY'
import os, torch
print(torch.__version__, torch.version.cuda)
assert torch.version.cuda == "12.4"
if os.environ["RMBENCH_BUILD_ONLY"] != "1":
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(0))
PY
for include in "$envdir"/lib/python3.10/site-packages/nvidia/*/include; do
    if [[ -d "$include" ]]; then export CPATH="${CPATH:+$CPATH:}$include"; fi
done
cat > "$receipt/inference.txt" <<'REQ'
numpy==1.26.4
scipy==1.10.1
scikit-learn==1.5.2
scikit-image==0.24.0
sapien==3.0.0b1
mplib==0.2.1
toppra==0.6.3
transforms3d==0.4.2
gymnasium==0.29.1
trimesh==4.4.3
open3d==0.18.0
opencv-python==4.10.0.84
imageio==2.34.2
imageio-ffmpeg==0.6.0
matplotlib==3.9.4
h5py==3.12.1
pyglet<2
pyyaml
termcolor
rich==13.9.4
pydantic==2.10.6
omegaconf==2.3.0
transformers==4.57.1
accelerate==1.5.2
huggingface-hub==0.36.0
diffusers==0.35.2
openai==1.76.2
einops
pillow
tiktoken
av==14.2.0
warp-lang==1.12.0
numpy-quaternion==2023.0.4
yourdfpy==0.0.56
pybind11==2.13.6
importlib_resources
iopath==0.1.10
fvcore==0.1.5.post20221221
REQ
pip_install --prefer-binary -r "$receipt/inference.txt"
pip_install 'setuptools==69.5.1' 'setuptools_scm==8.1.0'
"$py" - <<'PY'
from pathlib import Path
import sysconfig, sys
import imageio_ffmpeg
env = Path(sys.prefix)
site = Path(sysconfig.get_path("purelib"))
for file, old, new in [
    ("sapien/wrapper/urdf_loader.py", '"r") as', '"r", encoding="utf-8") as'),
    ("mplib/planner.py", "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
                         "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"),
]:
    path = (site/file).resolve()
    assert path.is_relative_to(env)
    text = path.read_text()
    if old in text:
        path.write_text(text.replace(old, new))
    if new not in path.read_text():
        raise RuntimeError(f"RMBench patch did not match {path}")
ffmpeg = env/"bin/ffmpeg"
if not ffmpeg.exists():
    ffmpeg.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
PY
ffmpeg -version | sed -n '1p'
cat > "$receipt/choices.txt" <<EOF
RMBench fbd96fc57adef6d2915034fdefbc3f85899873c2, inference-only subset for Mem-0 M1.
Mem-0 inference upgrades simulation torch 2.4.1 to 2.6.0 CUDA 12.4 and huggingface-hub 0.25.0 to 0.36.0.
Training, dataset conversion, Azure description generation, lint and torchcodec packages omitted.
FFmpeg from imageio-ffmpeg, SAPIEN and MPLib edits from script/_install.sh within venv only.
FlashAttention 2.7.4.post1 for the upstream torch 2.6 wheel, replacing 2.6.1.
PyTorch3D V0.7.8 release in place of floating stable. cuRobo v0.7.8 from archive.
cuRobo compilation parallelism capped at two NVCC threads per job.
MAX_JOBS=$MAX_JOBS TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST CUDA_HOME=$CUDA_HOME
EOF
abi=$("$py" -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')
wheel="flash_attn-2.7.4.post1+cu12torch2.6cxx11abi${abi}-cp310-cp310-linux_x86_64.whl"
if ! "$py" -c 'from flash_attn import flash_attn_func' 2>/dev/null; then
    if fetch "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/$wheel" "$downloads/$wheel"; then
        pip_install --no-deps "$downloads/$wheel"
    else
        echo 'Wheel unavailable. Building FlashAttention from its release.' >&2
        pip_install --no-build-isolation --no-deps 'flash-attn==2.7.4.post1'
    fi
fi
source_release() {
    local repo="$1" tag="$2" target="$3"
    local file="$downloads/$target.tar.gz" dst="$work/rm-build/$target"
    fetch "https://codeload.github.com/$repo/tar.gz/refs/tags/$tag" "$file"
    mkdir -p "$dst"
    tar --strip-components=1 --no-same-owner -xzf "$file" -C "$dst"
}
if ! "$py" -c 'import torch; from curobo.curobolib import geom_cu, kinematics_fused_cu' 2>/dev/null; then
    source_release NVlabs/curobo v0.7.8 curobo-0.7.8
    src="$work/rm-build/curobo-0.7.8"
    sed -i 's/--threads=8/--threads=2/' "$src/setup.py"
    SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 pip_install --no-build-isolation --no-deps -v -e "$src"
fi
if ! "$py" -c 'import torch; from pytorch3d import _C' 2>/dev/null; then
    source_release facebookresearch/pytorch3d V0.7.8 pytorch3d-0.7.8
    FORCE_CUDA=1 pip_install --no-build-isolation --no-deps -v "$work/rm-build/pytorch3d-0.7.8"
fi
"$py" -m pip freeze --all > "$receipt/freeze.txt"
"$py" -m pip check
if [[ "$RMBENCH_BUILD_ONLY" == 1 ]]; then
    echo "Compiled for $TORCH_CUDA_ARCH_LIST. Pending GPU and renderer checks." | tee "$receipt/compiled"
    exit 0
fi
fi
export LD_LIBRARY_PATH="$work/graphics/lib:${LD_LIBRARY_PATH:-}"
export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-$SLURM_JOB_ID"
mkdir -pm 700 "$XDG_RUNTIME_DIR"
export PATH="$work/../room_rearrangement/vulkan-tools/bin:$PATH"
cd "$root"
PYTHONPATH="$root:$root/policy:$root/policy/Mem-0:$root/description/utils" "$py" - <<'PY' | tee "$receipt/imports.txt"
import importlib, torch
from flash_attn import flash_attn_func
from pytorch3d.ops import sample_farthest_points
from curobo.wrap.reacher.motion_gen import MotionGen, PoseCostMetric
from envs.robot.planner import CuroboPlanner
for name in ("envs.observe_and_pickup","envs.put_back_block","envs.rearrange_blocks",
             "envs.swap_T","envs.swap_blocks","Mem-0","generate_episode_instructions"):
    importlib.import_module(name)
    print("imported", name)
q = torch.randn(1, 8, 2, 64, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(flash_attn_func(q, q, q)).all()
points, _ = sample_farthest_points(torch.rand(1, 8, 3, device="cuda"), K=2)
assert points.shape == (1, 2, 3)
torch.cuda.synchronize()
print("CUDA extensions passed")
PY
"$py" script/test_render.py 2>&1 | tee "$receipt/render.txt"
if ! grep -q 'Render Well' "$receipt/render.txt"; then
    "$py" -c 'from script.test_render import Sapien_TEST as Test; Test.setup_scene(object.__new__(Test))'
    die "SAPIEN renderer could not initialize. See $receipt/render.txt"
fi
printf 'Ready. Source %s/activate_rmbench.sh\n' "$envdir" | tee "$receipt/ready"
