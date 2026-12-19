# Reproducing the plate load screen

Use the [original LIBERO environment](../physical_libero_20261213/reproduction.md), hashes and unmodified saved fixture snapshots. The local run used the pre-existing LIBERO, robosuite and MuJoCo installation on Apple Silicon. No GPU, held-out evaluation or remote inference is required. The prior run supplies the standard-mass action table and the camera archive's static body transforms. The current study never reads pixel values as model inputs.

These commands assume Bash, the project root, and an empty output directory apart from the three protocol files. Collectors skip existing family records, and analyses refuse to overwrite completed JSON. To rebuild on this machine without touching existing evidence, stage the scripts, protocols and parent directories in a fresh tree.

```bash
set -eu
BASE="$PWD"
dst="$(mktemp -d "$BASE/build/load-libero.XXXXXXXX")"
out=runs/libero_extension_20261214
mkdir -p "$dst/scripts/evaluate" "$dst/scripts/aggregate_results" "$dst/tests/pusht" "$dst/build" "$dst/$out"
cp scripts/evaluate/physical_libero{,_score}.py scripts/evaluate/libero_extension*.py "$dst/scripts/evaluate/"
cp scripts/aggregate_results/libero_extension_plot.py "$dst/scripts/aggregate_results/"
cp tests/pusht/test_libero_extension.py "$dst/tests/pusht/"
cp "$out/"{analysis,protocol,transfer_protocol}.md "$dst/$out/"
ln -s "$BASE/runs/physical_libero_20261213" "$dst/runs/"
ln -s "$BASE/build/libero_physical" "$dst/build/"
cd "$dst"
export LIB="$HOME/Desktop/agentic_wm/.runtime/LIBERO"
export PY="$HOME/Desktop/agentic_wm/.venv/bin/python"
export DIR="$PWD/build/libero_extension_20261214"
mkdir -p "$DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD:$LIB"
export MPLCONFIGDIR="$DIR/mpl" NUMBA_CACHE_DIR="$DIR/numba" XDG_CACHE_HOME="$DIR"
export LIBERO_CONFIG_PATH="$PWD/build/libero_physical/config"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$PY" -B scripts/evaluate/libero_extension_collect.py --part 0 &
p0=$!
"$PY" -B scripts/evaluate/libero_extension_collect.py --part 1 &
p1=$!
wait "$p0"
wait "$p1"
"$PY" -B tests/pusht/test_libero_extension.py
"$PY" -B scripts/evaluate/libero_extension_score.py
"$PY" -B scripts/evaluate/libero_extension_transfer.py
"$PY" -B scripts/evaluate/libero_extension_check.py
"$PY" -B scripts/evaluate/libero_extension_replay.py
"$PY" -B scripts/aggregate_results/libero_extension_plot.py
```

The parent solver uses the same pose controller, calibration targets, controller initialization, command list, workspace checks and reward predicate across conditions. The two loaded siblings multiply mass and principal inertias by ten before calling MuJoCo's `mj_setConst` and restoring each snapshot. The plate collision geometries receive the specified sliding coefficient. The two intervention variables are plate density and surface friction. Density changes inertia as well as mass, so the experiment cannot separate translational and rotational responses to density.

The collector reads paired snapshots from `build/libero_physical/f1` and transforms from `build/libero_physical/rgb_saved`. The [family receipts](families/) contain parent hashes, new outcomes (including endpoint positions, orientations, native rewards, distances, workspace violations, commands and effort), load values, gripper traces and elapsed timings. Rebuilding changes timings and therefore hashes. Compare sensor traces, outcomes, choices and family statistics across machines. Floating-point simulation and SVD implementations can differ between platforms.

The [scorer](../../scripts/evaluate/libero_extension_score.py) checks hashes and recomputes the contact counts and all 16-way action outcomes. The calibration and projection models fit only 12 training families. The [independent checker](../../scripts/evaluate/libero_extension_check.py) uses sorted neighbor distances, verifies irreversible write paths, reconstructs the primary and secondary action successes and rechecks family intervals. The [replay](../../scripts/evaluate/libero_extension_replay.py) reissues four hover commands under both loads at each friction. It also repeats eight pushes, including a nominal-density sham update using the same MuJoCo reinitialization path as the heavy siblings. Hardware timings exclude task design and the prior run unless indicated.
