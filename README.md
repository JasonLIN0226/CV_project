# Memory retention for world models

Choose which observations a frozen world model keeps. The selector sees the retained records and one new record, makes an irreversible deletion, and passes the resulting memory to the next decision.

The [method code](src/retention/methods) works with arrays or callbacks. It has no environment imports. An [environment](src/retention/environments) supplies observations, a frozen forecast or cost function, and measurements. [Baselines](src/retention/baselines/README.md) use the same streaming interface where applicable. Model choices, objectives and training budgets live in [configuration files](configs).

The [Agent Log](docs/agent-log.md) describes how we divided the work, where the agent failed and how we verified the results. [Xintong's log](docs/agent-log-xintong-yang.md) covers Xintong's work on Gate, Synergy, Motion v2 and early PushT data. [The PushT log](docs/agent-log-pusht.md) covers the hidden-centre-of-gravity PushT variants, their predictor and the deletion-cost scorer. [Xiangyu's log](docs/agent-log-xiangyu-lin.md) covers the Gate holdout, the comparison with two-slot C2R and the Motion v2 follow-up.

## Sampled retention

Our method samples memory paths through recorded episodes and charges each deletion for the loss that follows it. Two estimators compute this remaining loss. The [policy gradient](src/retention/methods/sampled_risk.py) (PG) sums it along the sampled paths. The [backward actor-critic](src/retention/methods/actor_critic.py) (AC) fits a critic from the last decision to the first. We fit both and keep the one with lower loss on held-out training groups. This selects PG on the three video tasks and AC on FetchSlide. We set this rule after evaluating both estimators, so the table shows both. Only the actor runs at deployment. Each estimator uses one configuration across tasks ([PG](research/runs/unified_tuning_20261220/selection.json), [AC](configs/actor-critic.json)).

| Task and metric | PG | AC | Baseline | Gain over baseline [95% CI] |
|---|---:|---:|---|---|
| Cued turn, 25 frames, route accuracy (%) ↑ | **87.37** | 59.64 | Future similarity, 54.69 | 32.68 [26.69, 38.15] |
| Cued turn, 41 frames, route accuracy (%) ↑ | **86.98** | 51.43 | Future similarity, 52.47 | 34.51 [29.95, 38.67] |
| Occlusion, MSE ↓ | **0.006395** | 0.014986 | PaFu-KV, 0.010796 | 0.00440 [0.00393, 0.00489] |
| PushT, clean, MSE ↓ | **0.3976** | 0.4061 | PaFu-KV, 0.4056 | 0.0079 [0.0057, 0.0102] |
| PushT, distractors, MSE ↓ | **0.5191** | 0.5218 | SPACE, 0.5213 | 0.0022 [0.0017, 0.0027] |
| Modified FetchSlide, success (%) ↑ | 45.26 | **72.68** | Neural imitation, 61.50 | 11.18 [9.36, 12.91] |

Bold marks the chosen estimator, which beats the baseline in every row. The baseline is the best published selector we adapted for occlusion and PushT, future-similarity supervision for cued turns and full-history imitation for FetchSlide. The [video](research/runs/unified_tuning_20261220/results.md) and [FetchSlide](research/runs/sampled_value_20261221/kernel/results.md) reports give the paired comparisons.

Some controls score better still. A selector trained on local deletion labels predicts 94.53% of 41-frame turns. On PushT, [policies trained on precomputed costs](research/runs/sampled_value_20261221/transfer/results.md) of every pair reach 0.3912 clean and 0.5183 with distractors. With distractors, a recurrent compressor (0.5075) and hiding all older frames (0.5156) also do better. After occlusion, a simple salience threshold scores about the same (0.006378). On FetchSlide, exhaustive fitted values reach 73.73% and a peak rule built for the task reaches 76.12%.

The [implementation and experiment index](research/README.md) for *What is worth keeping? Learned context management for world models* covers the four tasks, baselines, ablations and appendix studies. From the repository root with Python 3.11, use the [saved policies and paired scores](evidence/paper/README.md).

```sh
python -m pip install numpy==1.26.4 torch==2.5.1 -e .
retention verify paper
retention replay actor-critic
```

`verify paper` recomputes the PG and AC columns from per-example scores. `replay actor-critic` reruns the saved AC policies on FetchSlide. The trained PG weights are not included. The original video training requires external assets.

## Reproduce the results

Run from this checkout with Python 3.11. The first two checks require only NumPy. They run offline once the packages are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 -e .
retention verify
retention refit values
```

`verify` recomputes the archived metrics. Select one suite with `retention verify motion`, `pusht`, `fetch` or `legacy`. Commands print JSON. The refit commands exit with a failure if any retained record or command differs from the reference.

| Environment | Included evidence and checks |
|---|---|
| [FetchSlide](evidence/fetch/README.md) | Train 12 fitted policies from simulation outcomes. Recompute 835,584 commands from saved memories and 198 paired intervals. Optionally retrain all 45 neural fits and run MuJoCo. |
| [Motion v2](evidence/motion/README.md) | Recompute nine paired comparisons, including observed-future versus imitation training, eviction timing and PaFu-KV. |
| [PushT](evidence/pusht/README.md) | Recompute both renderings, 28 panel rows per rendering, final versus dense feedback and exact versus sampled training. Three historical rows use seed means. |
| [Gate and Synergy](evidence/legacy/README.md) | Rebuild the original 32 displayed entries from archived Gate trials and Synergy fit metrics. See the guide for precision differences. |

The full FetchSlide neural check uses the CPU. The reference ran on Apple silicon with NumPy 1.26.4 and PyTorch 2.7.1. Platform and library changes can alter greedy choices near ties. Use `--seed 17` for a single seed.

```sh
python -m pip install torch==2.7.1
retention refit neural
OMP_NUM_THREADS=1 python -m unittest discover -s tests
```

To regenerate the primary physical evaluation, install the simulation extras and rerun the launches. The first command below the install checks one setup. The next checks all 64.

```sh
python -m pip install -e '.[simulation]'
python -m retention.environments.fetch_sim --split critic --indices 0
python -m retention.environments.fetch_sim --split critic --indices $(seq 0 63)
```

The physical result is a single loading decision with a fixed servo in a modified simulator. Fitted future regret succeeded on 6,040 of 8,192 inventories (73.73%). The matched fixed-pair control scored 50.34%, neural imitation 61.50% and the peak rule 76.12%. The uncertainty calculation resamples 64 setups. The 8,192 inventories are dependent within setup.

For Motion, PushT, Gate and Synergy, the compact files support score reproduction. Repeating the original training also requires the source datasets, pretrained weights and training recipes. The [working snapshot](https://github.com/JasonLIN0226/CV_project/tree/5dc88299de31f89c19401812c5c0c7d5f64d8d84) preserves those scripts and asset instructions. Its local scratch files and third-party assets are separate. Each evidence folder includes an exporter for rebuilding the compact records.

## Choose a method

| Method | Training signal | Implementation |
|---|---|---|
| Sampled policy gradient (PG) | Sample irreversible decisions and propagate each later cost to every preceding decision with a leave-one-out baseline | [Sampled risk](src/retention/methods/sampled_risk.py) |
| Sampled backward actor-critic (AC) | Regress later costs on sampled survivor sets and project the improved policy onto a fixed clock basis | [Actor-critic](src/retention/methods/actor_critic.py) |
| Fitted future values | Average the realized cost after later decisions of the fitted policy, conditional on surviving symbols and time | [Value tables](src/retention/methods/value.py) |
| Fixed survivors | Score each possible surviving pair immediately as final | Same table with `continuation="fixed"`, or neural cross-entropy with `mode="ce"` |
| Soft improvement | Include KL to uniform in the continuation and take the modal action at deployment | Same table with `continuation="soft"` |
| Exact policy gradient | Differentiate the expected cost over the selector's own later decisions | [Neural pair policy](src/retention/methods/neural.py) and [general exact recursion](src/retention/methods/exact.py) |

The fitted estimator groups all feasible prefix pairs by clock and symbol pair. This is an approximation when different histories map to the same symbols. The fitted and neural training recipes use two historical slots. For other budgets, `exact_risk` and `sampled_risk` accept the same callbacks and weights. An exact recursion requires histories to agree on the policy and costs whenever they have the same retained indices and clock. Its state count grows combinatorially.

The initial memory fills with the first B eligible items. At clock t the item with index B+t arrives. The logit callback receives the current B+1 indices. The cost callback receives B retained indices after deletion. Supply only causal information to the logit callback. Weight only the last clock for terminal feedback, or use a nonnegative vector over clocks for intermediate feedback. A sampled callback can forecast only visited memories. Refitting from a precomputed cost table saves no world-model calls during table construction.

## Apply the same methods to a new environment

Prepare separate train and evaluation archives with matching feature definitions. Keep recent context outside the eviction candidates. Use one of two formats.

* For measured pair costs, store `cost_mse`, `cost_imitation`, or any named `cost_<objective>` as [N,T,T]. Only the upper triangle i < j is used. Supply real-valued `features[N,T,D]` for neural policies or integer `symbols[N,T]` and a scalar `alphabet_size` for the fitted estimator.
* For raw forecasts, store `features`, `forecasts[N,T,T,H,Dout]`, `observed[N,H,Dout]` and optionally `full[N,H,Dout]` for imitation. Include symbols and alphabet size for fitted policies. A [Python callback](src/retention/environments/forecasts.py) can supply pair forecasts without materializing the full tensor.

```sh
retention train values --config configs/prediction.json \
  --train train.npz --evaluate test.npz --save outputs/value-fits
retention train neural --config configs/forecast-neural.json \
  --train train.npz --evaluate test.npz --save outputs/neural-fits
```

These two examples compare both MSE and imitation. Remove imitation from the configuration when the world model cannot accept full history. The CLI writes a new directory containing the configuration and numeric weights in NPZ format. Load one with `retention.persistence.load(path)`. For direct use in Python, pass a data adapter and configuration to [fit_values or fit_networks](src/retention/training.py). Only the cost adapter needs to know how observations map to a task objective.
