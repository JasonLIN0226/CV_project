# Reproducing the FetchSlide qualification experiments

These are local CPU development runs. Work from the repository root. No training or simulation ran on a cluster login node. The user authorized local compute. No remote Git, file copy or confirmation inference is involved.

## Environment and data

The simulation environment uses Python 3.11.14, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.9.1, Gymnasium 1.4.0, Gymnasium-Robotics 1.4.2 and MuJoCo 3.3.7. PyTorch 2.7.1 ran on CPU in the pretrain environment with NumPy 2.2.6, or with the simulator's NumPy loaded first. A combined environment with these packages suffices to exercise the tests. Do not assume the temporary paths on this Mac persist on another machine. See [transfer audit](transfer_audit.md) for a numerical near-tie across the two NumPy versions.

The bank builders write under `build/fetch_qualification/`. The local binary banks are generated artifacts. The protocol Markdown, hashes, decision arrays, paired family estimates and checks live under `runs/physical_fetch_20261213/`. Most scripts reserve filenames with exclusive creation and check hashes of the original protocols. To rebuild, use a separate clean copy with the original source files and protocol Markdown, without copying the generated bank or result files. Do not delete or overwrite the archived evidence. The original [control audit](audit.md), [load audit](load_audit.md), [collision audit](collision_audit.md) and [transfer check](transfer_audit.md) describe checks against existing receipts.

The commands below assume the named packages are installed together and `PY` is set to that interpreter. With split interpreters, use PyTorch for GRU fits, the simulator environment for physics and sklearn, and the combined environment for mixed stages. Existing documentation about which environment ran each step takes precedence over bytewise comparisons of receipts. Machine timings, dictionary order and file hashes may differ on a rebuild.

```bash
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build/fetch_qualification
sim=scripts/evaluate/physical_fetch
score=scripts/aggregate_results/physical_fetch
out=runs/physical_fetch_20261213
```

## Base and heterogeneous friction

```bash
"$PY" "${sim}_launch.py" --split train
"$PY" "${sim}_launch.py" --split dev
"$PY" "${score}_launch.py"
"$PY" "${sim}_patches.py"
for k in constant patches; do "$PY" "${score}_controls.py" "$k"; done
"$PY" "${score}_gru_eval.py" constant patches
"$PY" "${score}_filter.py" both
"$PY" "${score}_filter_belief.py" both
"$PY" "${score}_audit.py" --gru | "$PY" "${score}_audit.py" --audit
```

## Compositions and transfer across calibration speeds

```bash
for k in stations station_gru tandem offset resolution dispatch variable recheck; do
  "$PY" "${score}_${k}.py"
done
for phase in filters belief gru report; do "$PY" "${score}_compact.py" "$phase"; done
for phase in fixed filters gru report; do "$PY" "${score}_crosscal.py" "$phase"; done
for phase in train fixed filters gru report; do "$PY" "${score}_crosscal_search.py" "$phase"; done
"$PY" "${score}_crosscal_diagnosis.py"
```

## Mass, calibration, capacity and generalization

```bash
"$PY" "${sim}_load.py"
"$PY" "${score}_load.py"
"$PY" "${score}_load_audit.py" --gru | "$PY" "${score}_load_audit.py" --audit
for phase in train evaluate; do "$PY" "${score}_summary.py" "$phase"; done
"$PY" "${score}_summary_checks.py"
"$PY" "${score}_local_evidence.py"
"$PY" "${score}_capacity.py"
"$PY" "${score}_goal_time.py"
"$PY" "${score}_goal_time_checks.py"
"$PY" "${sim}_transfer.py"
"$PY" "${score}_transfer.py"
"$PY" "${score}_transfer_audit.py"
"$PY" "${score}_figure.py"
```

The figure requires Matplotlib. The [reactive controller](servo_reproduction.md) has separate commands because its training pilot, frozen prefix, and repeated execution use a different command family.

## Two-puck impacts

```bash
"$PY" "${sim}_collision.py"
"$PY" "${score}_collision.py"
for stage in idle single train dev; do "$PY" "${score}_collision_audit.py" "$stage"; done
"$PY" tests/pusht/test_physical_fetch_collision_audit.py --exposure
"$PY" "${score}_impact_probes.py"
"$PY" "$out/impact_probes_sensitivity.py"
"$PY" "${sim}_impulse.py"
for k in impulse impulse_checks bandwidth proprioception rich thin; do
  "$PY" "${score}_${k}.py"
done
"$PY" "${sim}_length.py"
"$PY" "${score}_length.py"
"$PY" "${score}_length_audit.py" all
"$PY" "${score}_joint_checks.py"
"$PY" "${score}_likelihood.py"
"$PY" "${score}_likelihood_checks.py"
"$PY" "${sim}_replicate.py"
"$PY" "${score}_replicate.py"
"$PY" "${score}_replication_check.py"
"$PY" "${score}_replication_audit.py"
"$PY" "${score}_replication_audit.py" --scores
"$PY" "${score}_noise.py"
"$PY" "${score}_noise_checks.py"
"$PY" "${score}_five_bound.py"
"$PY" "${score}_replication_figure.py"
"$PY" -m unittest discover -s tests/pusht -p 'test_physical_fetch*.py'
```

## Statistical interpretation

F1 compares the best empirical shared action with the mean of individual statewise maxima, including ties. The fitted recent prior is a distinct comparator. E3 uses three development thresholds. The full-history improvement over recent is at least 15 points, recovery by feasible causal writes is at least 70% of that benefit and the best eligible simple alternative trails by at least ten points. One failed comparison can reject a candidate without running every remaining control. A positive claim requires the entire panel. A sampled best-pair ceiling applies only to the fixed observation, admissible memory format, command set, decoder and development families.

Unless a sub-study states otherwise, intervals use 20,000 paired resamples of whole physical fixture families, seed 191223. Goals, siblings and repeated orders remain together. Compositions use whole disjoint fixture groups. Changes after inspecting results, hyperparameter search, choosing the strongest observed control, and sensitivity analyses mean that these intervals describe development evidence, without multiple-testing correction. No family in the independent confirmation set was used.

## Verify the original evidence

Run these from the original project root containing both studies and all original local banks. The first script validates links, JSON and bank hashes against receipts. It creates the local manifest once and compares it on subsequent runs. Newly regenerated banks and timing fields can change the hashes.

```bash
"$PY" scripts/aggregate_results/physical_qualification_index.py
shasum -a 256 -c runs/roadmap_20261212/physical-qualification-20261214.sha256
```
