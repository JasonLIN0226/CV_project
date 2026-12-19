# Reproducing the FetchPush screens

Use the [local simulation environment](../physical_fetch_20261213/reproduction.md) with PyTorch. All simulation and fitting ran on local CPU. Set PY to a Python 3.11 interpreter with those packages. The original interpreter for simulator work was /private/tmp/cvwm-fetch-env/bin/python. The mixed local setup also appended the Python 3.11 base installation's site-packages for PyTorch. The plotting script invokes the interpreter named by FETCH_SIM_PYTHON for rendering. It uses Matplotlib and needs a working graphics context.

## New execution

Use a fresh copy with scripts and the protocol documents, preserving the original evidence separately. The scripts use exclusive creation for results and check upstream receipt hashes. The scripts for the physics audits generate JSON. The Markdown audit summaries interpret those outputs.

```bash
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build/fetchpush
sim=scripts/evaluate/physical_fetchpush
score=scripts/aggregate_results/physical_fetchpush
"$PY" "${sim}_pose.py"
"$PY" "${score}_pose.py"
"$PY" "${score}_physics.py"
"$PY" "${score}_precision.py"
"$PY" "${sim}_insert.py"
"$PY" "${score}_insert.py" physics
"$PY" "${score}_insert_physics.py"
"$PY" "${score}_insert.py" yaw
"$PY" "${score}_insert.py" coarse
"$PY" "${score}_controls_check.py" --refit --save
"$PY" "${score}_gru.py"
FETCH_SIM_PYTHON="$PY" "$PY" "${score}_figure.py"
```

## Grouping

Each of the original nine siblings is crossed with three arrangement values. The vectorized scorer uses the old nine-row helper by splitting the 27 rows into contiguous blocks. It recombines the three blocks within the original setup before resampling. All final metrics use 48 independent development units. The [independent replay](control_check.md) validates the final results against the 27-row form.
