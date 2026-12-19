# Reproducing the LIBERO plate study

[Results](README.md) · [Action study](protocol.md) · [Estimator](analysis.md) · [Vision](vision_protocol.md) · [Memory comparison](e3_protocol.md) · [Verification](verification.json)

## Inputs

The local run used Apple M4 Pro CPU compute, Python 3.10.19, LIBERO 0.1.0 [at this revision](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01), MuJoCo 2.3.7, robosuite 1.4.0, NumPy 1.26.4 and PyTorch 2.14.1. The existing installation, in `~/Desktop/agentic_wm/` with `requirements-sim.lock`, was read only. Graphics used offscreen MuJoCo rendering with local access to macOS graphics. No remote inference was involved. The task and pilot fixture hashes are pinned in [the simulator driver](../../scripts/evaluate/physical_libero.py).

Design used initial fixture 0 and a read of the arm path in demonstration 4 of [the public LIBERO-Goal data](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal). The scripts require only the simulator assets and the original initial fixture. The demonstration was never a candidate trajectory. No fitting, scoring or intervals include fixture 0.

## Rebuild in a clean directory

The drivers reject existing family or replay files and check source and protocol hashes. Start in the project root. These Bash commands create a fresh staging copy under the ignored build directory. Another installation can point `LIB` to the LIBERO checkout and `PY` to its interpreter.

```bash
set -eu
mkdir -p build
dst="$(mktemp -d "$PWD/build/libero-reproduction.XXXXXXXX")"
run=runs/physical_libero_20261213
mkdir -p "$dst/scripts/evaluate" "$dst/tests/pusht" "$dst/$run"
cp scripts/evaluate/physical_libero*.py "$dst/scripts/evaluate/"
cp tests/pusht/test_physical_libero.py "$dst/tests/pusht/"
cp "$run/"*protocol.md "$run/analysis.md" "$dst/$run/"
cd "$dst"
export LIB="$HOME/Desktop/agentic_wm/.runtime/LIBERO"
export PY="$HOME/Desktop/agentic_wm/.venv/bin/python"
export DIR="$PWD/build/libero_physical"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD:$LIB:$DIR"
export MPLCONFIGDIR="$DIR/mpl" NUMBA_CACHE_DIR="$DIR/numba" XDG_CACHE_HOME="$DIR"
export LIBERO_CONFIG_PATH="$DIR/config"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
assets: $LIB/libero/libero/assets
bddl_files: $LIB/libero/libero/bddl_files
benchmark_root: $LIB/libero/libero
datasets: $LIB/../datasets
init_states: $LIB/libero/libero/init_files
EOF

script=scripts/evaluate/physical_libero
"$PY" "$script.py" --seeds 0
"$PY" "${script}_render.py"
"$PY" "$script.py" --seeds 13001 13005 13009 13013 13017 13021 13025
"$PY" "$script.py" --seeds 13002 13006 13010 13014 13018 13022 13026
"$PY" "$script.py" --seeds 13003 13007 13011 13015 13019 13023 13027
"$PY" "$script.py" --seeds 13004 13008 13012 13016 13020 13024 13028
"$PY" "${script}_score.py"
"$PY" "${script}_vision.py"
"$PY" "${script}_camera_score.py"
"$PY" "${script}_reactive.py"
"$PY" "${script}_e3.py"
for i in 0 1 2
do
    "$PY" "${script}_replay.py" --part "$i"
done
"$PY" -B tests/pusht/test_physical_libero.py
"$PY" "${script}_check.py"
```

The four family commands ran concurrently in separate single-thread processes here. The three replay partitions can likewise run together. Preserve each worker's seed ordering. [Family files](families/) include elapsed times, version metadata, hashes, native rewards and endpoint coordinates. Rebuilding produces different timestamps and file hashes. Compare action outcomes and scores. The snapshots and uncompressed RGB values in compressed NumPy archives are in `build/libero_physical/{f1,rgb_saved,press}/` on this machine and are regenerable. Matching checks require these local files. Camera rendering or integration can differ across machines.

## Audit

- The study generated 1,344 original action continuations and 84 first-action repeats across 28 resets and three frictions. The driver verified each repeat exactly. The 153,297 simulator commands include setup, probes, common suffix, continuations and repeats. The separate fixture used 5,312 commands. The four workers together spent 1,198 seconds on family simulation. Among the 768 evaluation branches none left the recorded workspace limits.
- The initial camera attempt tried to regenerate each hover state from a reset. Its second reset differed from the saved 390-value integration state by at most 1.79 × 10⁻⁸. This halted that attempt. Exclude the partial `rgb/` receipt and cache. The [final camera driver](../../scripts/evaluate/physical_libero_vision.py) restores the stored hover integration state and gripper drive after a seeded placement reset. It checks exact agreement on all 252 calibration trials and 84 decision snapshots, and records static body transforms for later replay. Only [rgb_saved](rgb_saved/) enters scores.
- The [reactive control](../../scripts/evaluate/physical_libero_reactive.py) obtains the last four frames of each shared press prefix. The [replay check](../../scripts/evaluate/physical_libero_replay.py) restored saved snapshots and checked all 206 distinct chosen branches for the fixed, causal and reactive policies exactly, using another 18,382 simulator commands. See [replay receipts](replayed/).
- The [independent numerical check](../../scripts/evaluate/physical_libero_check.py) recomputed pair choices using direct squared pixel distances, verified all 3,024 pair outcomes, checked feasibility of every reported retention path, and reconstructed 94 estimates with grouped intervals. The [unit tests](../../tests/pusht/test_physical_libero.py) supplement these checks.

The protocol's state-gain screen applies to the gap between perfect state knowledge and an optimal common action for each known reset. A fitted recent-only planner can fall short of that common optimum. Its empirical gap to a fitted history policy is a separate comparison. The pair ceiling is conditional on the same frozen action decoder, exact two-frame output and 16-action menu.
