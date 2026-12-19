# Split-surface FetchSlide reproduction

[Study design](protocol.md) · [Scoring plan](scoring.md) · [Seam intervention](diagonal.md) · [Replay test](replay.md)

Use a clean development copy with the source and locked design Markdown files and no generated outputs. Leave archived scores intact. The writers reserve files by exclusive creation. The study used the local CPU fallback with at most two workers. Python 3.11, Gymnasium Robotics 1.4.2, MuJoCo 3.3.7 and NumPy 1.26.4 were used in the original FetchSlide environment. PyTorch 2.7.1 ran on CPU. The plotting script separately used Matplotlib 3.10.6. Use a combined Python environment for the commands below and run from the repository root. The earlier [FetchSlide source](../physical_fetch_20261213/reproduction.md) supplies the common setup functions. No earlier binary banks are required.

```bash
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build/slide_next_20261214
export MPLCONFIGDIR="$PWD/build/slide_next_20261214/mpl"
s=scripts/evaluate/slide_next
python "${s}_pilot.py"
python "${s}.py"
python "${s}_score.py" fit
python "${s}_score.py" evaluate
python "${s}_gru.py"
python "${s}_audit.py"
python "${s}_live.py"
python "${s}_diagonal.py"
python "${s}_follow.py"
python "${s}_follow_audit.py"
python "${s}_live_diagonal.py"
python "${s}_decode.py"
python "${s}_cross.py"
python "${s}_cross_audit.py"
python "${s}_plot.py"
python "${s}_interaction.py"
python -m unittest discover -s tests/pusht -p 'test_slide_next.py'
```

The first pilot explored steering on one fixture. A second informal launch pilot tried changing power after four ticks on another training-design seed. Some transitions barely altered the release, so the development menu kept 16 constant powers and directions with a clipped last active tick. Neither pilot contributes to the score. An invalid axis in the initial prefix assertion interrupted the first collection attempt. The corrected collector checked all restored histories, repeated one of 16 candidates for each sibling and used all 16 training probe commands to estimate the empirical observation model. No partially collected outputs entered the final bank.

## Trials and measurements

- The physical [training](train.json) and [development](dev.json) receipts give generation times, versions, hashes and counts. The 48 training fixtures each have nine siblings, 16 calibration shots, 16 delivery actions and a repeated delivery. The 32 development fixtures each have nine siblings, eight calibrations, 16 delivery choices and a repeat. The straight and tilted layouts use 21,456 launches each. A launch consists of 26 robot commands at 40 ms each. The two layouts share the same setups. They supply paired evidence.
- [Live control](live.json) and its [tilted replication](diagonal_live.json) reran the eight probes and one goal for each of 288 siblings per layout. At each write the policy used the two stored bytes and the incoming token. The observed final pair, selected command and delivery trajectory matched the offline evaluation exactly for all 576 cases. Goals were allocated by seed and sibling. No additional independent cases were added. The two layouts and replays together use 48,096 launches and 1,250,496 control ticks excluding pilots, warm-up, fixture resets and interrupted work.
- The projected reference needs four action-value tables for each of six overflows and one final table. The three-token forecast scores the actions proposed from each of three possible retained pairs over all eight possible goals. The early-goal control runs the same process separately for each goal. Every table forecasts 16 × 8 success probabilities. No actual goal or current delivery pose is used by the causal reference until all writes finish. Fixed retention uses one final table. The belief alternative projects a sensor update eight times and computes one final table. It uses a separate 256-entry shared posterior dictionary for each command direction. The only persistent state during the trial is two one-byte addresses. Shared arrays and model parameters, public clock and current sensor are accounted separately.
- The [training-only grid](fit.json) used fourfold validation over 36 settings. On the straight layout it selected the split model with 1 mm standard deviation on the current pose, no lateral sign penalty and 0.5 times the summed squared octile error. The geometry-only model selected 0.5 mm. The [three GRU fits](gru.json) take one byte per calibration and regress all command success tables. They use 60 epochs, seeds 17, 29 and 43 and two quantized hidden coordinates. Their decision heads differ from the empirical profile model. They see eight probes per training profile, and the empirical world model has launch statistics from 16 probes per profile. This control tests physical task qualification. It cannot establish superiority of one selector learning rule over another.
- The [straight audit](audit.json) reconstructed 36,864 action-goal labels, 55,296 chosen outcomes, 124,416 donor outcomes and 46 intervals. The original calibrated policy produced no workspace violations among selected delivery actions. All 27 violations in the 4,608 candidate launches remain failures in the comparison. No calibration exited. The [tilted audit](diagonal_audit.json) reconstructs selected outcomes and checks cross-layout prefix equality. Both audits use the recorded traces and terminal geometry. Neither requires access to any confirmation data.

The current input is the fixture’s horizontal offset. All motions up to and including tick four are identical across hidden siblings for a given command. The fitted geometry-only rule has no access to calibration, and it does not actively replan. The privileged best common command is a more permissive bound for a policy that sees arbitrary feedback through tick four and must ultimately execute one of the same 16 releases. Later adaptive steering or a broader motion menu invalidates this bound. The environment changes friction by center position at physics substeps. The table-edge violation test uses the puck center at control ticks and permits partial overhang. No measured RGB, real robot dynamics or visual pretraining is assumed.

The real trials have deterministic outcomes conditional on the restored state. Average all nine physical siblings and eight goals within each fixture. Bootstrap 32 whole paired fixtures 20,000 times using seed 191223, preserving paired layouts, methods, goals and model seeds. Intervals are conditional on selected models and the sampled command order, with no multiplicity adjustment. The tests include fixture crossing, sensing and token encoding, memory size, irreversible writes, the analytic donor intervention and the 16-action schedule. Exact binary hashes can change across versions and reruns. For the original evidence only, run `shasum -a 256 -c runs/slide_next_20261214/SHA256SUMS`.
