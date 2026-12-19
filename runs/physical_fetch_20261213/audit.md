# FetchSlide physical replay and controller audit

**All 1,728 fresh counterfactual replays matched exactly.** The original [constant](protocol.md) and [three-material](patches.md) fixtures reproduce their stored outcomes. The audit also recovered 79,200 recorded launch choices and 203 paired intervals. These totals include repeated evaluations under different controllers. They do not add independent families.

[Machine-readable checks and hashes](audit.json) · [Audit code](../../scripts/aggregate_results/physical_fetch_audit.py) · [Six tests](../../tests/pusht/test_physical_fetch_audit.py)

## Physical state and matched outcomes

| Surface | Split | Families | Archived launch summaries checked | Fresh exact launches | Family–goal cases without a shared optimum |
|---|---|---:|---:|---:|---:|
| Constant | Training | 96 | 9,216 | 576 | 480 / 480 |
| Constant | Development | 48 | 4,608 | 288 | 240 / 240 |
| Three materials | Training | 96 | 9,216 | 576 | 470 / 480 |
| Three materials | Development | 48 | 4,608 | 288 | 234 / 240 |

The audit verified source, protocol and bank SHA-256 digests, recreated each seeded start and matched the four recent observations, calibration order and integration snapshot. The six siblings share those observations. Before each fresh launch the evaluator reinstated its unmarked surface and restored the integration state. The test used sibling order 5 through 0 and speed ID (seed + 7 + 3 × sibling) modulo 16. This differs from the original repeated ID on every profile. Each speed was tested 54 times per surface. Every 26-step trace, effort, endpoint, displacement, violation flag, goal distance and success bit matched the archive. For the other launches the audit recomputed these summaries from recorded traces. It did not rerun those trajectories.

For each profile and goal, every successful launch is optimal. If all launches fail, every launch ties. The audit intersects optimal action sets across the six siblings. The resulting test agreed in every cell with the check for zero difference between the state-informed value and the best common action. In development, constant friction yielded 96.39% versus 34.93%, and three materials yielded 94.72% versus 56.88%. A different optimal action establishes useful hidden information. It does not establish a need for learned retention.

## Decision replay

The [first screen](screen.json) drew random trial pairs using seed 18336. The later [matched controls](controls.md) used a streaming reservoir with seed 191210. Both reproduced under their own rules. The archived contact rule uses travel bin greater than zero, a motion proxy of at least 50 mm. An independent implementation recovered both causal and advance-goal pair decisions, including final stored bytes. The causal model had tied maximum write scores at 1,055 of 1,728 overflows on constant friction and 443 of 1,728 on three materials. The replay used the original first-max tie break. The reference is a one-step approximation. The evaluator also enumerated all 28 final pairs to check the privileged upper bound.

The [quantized GRU](../../scripts/evaluate/physical_fetch_gru.py) was refitted from the original three seeds on each surface. The [support and prototype](filter.md) and [belief](filter_belief.md) filters were rebuilt from training inputs. Every final compact state and launch choice matched. Bootstrap checks used the same 20,000 whole-family draws, seed 191223, evaluated independently via resampling counts. The findings apply to the modified single-cell development environments. [Composed orders](compact.md) have a separate replay.

## Reproduction on the Mac

The first interpreter supplies CPU PyTorch. The second supplies MuJoCo and scikit-learn. The audit checks an existing receipt for equality and never replaces a bank or fit. Use the repository root.

```bash
set -o pipefail
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
audit=scripts/aggregate_results/physical_fetch_audit.py
~/miniconda3/envs/pretrain/bin/python -B "$audit" --gru | /private/tmp/cvwm-fetch-env/bin/python -B "$audit" --audit
/private/tmp/cvwm-fetch-env/bin/python -B -m unittest discover -s tests/pusht -p test_physical_fetch_audit.py
```
