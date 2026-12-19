# Reproduction and audit trail

Use a separate copy with source files, protocols and output directories. Most writers refuse to replace existing evidence. All commands here start at the repository root, on the authorized local CPU fallback. The simulation used Python 3.11, MuJoCo 3.3.7, Gymnasium 1.4.0, Gymnasium Robotics 1.4.2, NumPy 1.26.4, Pillow and SciPy. The training and fitting environment used PyTorch 2.7.1 and NumPy 2.2.6. The two camera jobs require a working offscreen graphics context. Set SIM and FIT to interpreters in those environments. Use the simulator environment with PyTorch also available as MIXED. Keep the simulator NumPy first on its import path. Substituting the other NumPy version changed a replay by 4.6e−15 in a preliminary check. The final audit requires bitwise equality using the original environment.

~~~sh
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/build/fetch_turn/mpl"
mkdir -p build/fetch_turn runs/fetch_turn_20261214
"$SIM" scripts/evaluate/fetch_turn.py 7 dev train
"$FIT" scripts/aggregate_results/fetch_turn.py
"$SIM" scripts/aggregate_results/fetch_turn_audit.py
for i in 0 1 2 3; do
    "$FIT" scripts/aggregate_results/fetch_turn_controls.py "$i"
done
"$MIXED" scripts/aggregate_results/fetch_turn_interventions.py
"$SIM" scripts/evaluate/fetch_turn_camera.py
"$FIT" scripts/aggregate_results/fetch_turn_camera.py
"$SIM" scripts/evaluate/fetch_turn_reseat.py
"$FIT" scripts/aggregate_results/fetch_turn_reseat.py
"$FIT" scripts/aggregate_results/fetch_turn_selection.py
"$FIT" scripts/aggregate_results/fetch_turn_stations.py
"$FIT" scripts/aggregate_results/fetch_turn_address.py
"$FIT" scripts/aggregate_results/fetch_turn_exact.py
"$FIT" scripts/aggregate_results/fetch_turn_feedback.py
"$MIXED" scripts/aggregate_results/fetch_turn_live.py
"$FIT" scripts/aggregate_results/fetch_turn_compact.py fit
"$FIT" scripts/aggregate_results/fetch_turn_compact.py evaluate
"$FIT" scripts/aggregate_results/fetch_turn_capacity.py
"$FIT" scripts/aggregate_results/fetch_turn_three_bits.py
"$FIT" scripts/aggregate_results/fetch_turn_decode.py
"$FIT" scripts/aggregate_results/fetch_turn_decision.py
"$MIXED" scripts/aggregate_results/fetch_turn_decision_live.py
"$FIT" scripts/aggregate_results/fetch_turn_bits_plot.py
"$FIT" scripts/aggregate_results/fetch_turn_plot.py
"$FIT" scripts/aggregate_results/fetch_turn_report.py
"$FIT" -m unittest discover -s tests/pusht -p 'test_fetch_turn*.py'
~~~

For the two original Mac environments use the following command for each MIXED module, changing the final module name as appropriate.

~~~sh
/private/tmp/cvwm-fetch-env/bin/python -c 'import sys,os,runpy; sys.path.append(os.path.expanduser("~/miniconda3/envs/pretrain/lib/python3.11/site-packages")); runpy.run_module("scripts.aggregate_results.fetch_turn_interventions",run_name="__main__")'
~~~

## What is saved

The simulations write the integration states, recent context, all 20 measurements per stroke, commands, probe schedules and hidden interventions to the local build directory. [Training](train.json) and [development](dev.json) receipts include the generation source and bank hashes. All controllers are fit on training families, then frozen. The outputs archive selected actions for each fixture, hidden alternative and goal, probe codes or recurrent states where applicable, and checksums of the trained models. The per-episode hidden state is strictly separate from shared model weights and temporary inference arrays.

There were 69,120 training and 34,560 development trials in the original bank, including calibration. The per-setup replay checks added 5,184 repeats. A separate physics audit repeated 96 calibration strokes and tested 384 continuations, and the selected-action replay ran 480 deliveries. The camera experiment reproduced 6,912 calibrations. The perturbed experiment added 6,912 calibrations and 864 checks. Interleaving uses the original physical delivery table. The two live verification passes executed another 192 and 288 deliveries, respectively.

The 39,600-parameter set model uses a shared per-record network, mean and maximum, count, and an action-success head. It predicts the 16 outcomes for all ten requests at once. The 17,144-parameter GRU computes two quantized scalar updates per observation and one final prediction head. Each model uses 1,728 training histories per epoch, 60 epochs, 27 updates per epoch, and three seeds per task. Fit times, calls and individual scores are in the JSON. The GRU architecture, initialization and optimizer differ from the set model. This is a screen for headroom with different compact representations. A fair learned-selector comparison under one frozen pretrained world model remains separate.
