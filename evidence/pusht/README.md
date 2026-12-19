# PushT · paired forecast replay

These experiments measure standardized visual-feature MSE on 32 validation families per rendering. Each family contains three siblings. v5b has a clean marker and v5c adds distractors. The bounded frame selectors keep two history frames alongside four recent observations. Unbounded and teacher references have additional access. Metrics describe prediction quality on reused validation families. They do not measure executed robot success.

## Three separate comparisons

1. **Feedback timing.** Exact policy gradients use the current selector's own subsequent evictions. Terminal training uses the final query. Mixed training averages terminal error and mean pre-query error with equal weight. Each error averages horizons +6 and +12. Under greedy deployment, mixed training improved earlier predictions but retained no cue at the final query on either rendering.
2. **Gradient estimator.** The exact and 16-path sampled continuations share the same mixed-supervised initialization. The reported mixed MSE difference, exact minus sampled, was +0.00043 [−0.00447, +0.00517] on v5b and −0.00098 [−0.00911, +0.00669] on v5c. Neither interval demonstrates an advantage or equivalence. This study used a different world-model training setup. Compare scores within each study.
3. **Supervision target and literature controls.** The original supervised selector compares deletions with survivors held fixed until the query. Its imitation control changes the target to the full-history forecast. The panel also includes adaptations of PaFu-KV, WEAVER, Compress to Remember and FrameMorrow. The v5c write-once PaFu-KV control scored 0.45873 at +12 versus 0.47339 for the supervised selector. The paired interval on the difference crossed zero. The same validation data selected this comparison.

| Rendering | Final-only query MSE | Mixed query MSE | Mixed minus final-only, 95% interval |
|---|---:|---:|---:|
| v5b | 0.41681 | 0.62154 | +0.20473 [0.15832, 0.25169] |
| v5c | 0.50859 | 0.56935 | +0.06076 [0.04459, 0.07738] |

## What the verification does

From the repository root with NumPy available, run

```sh
PYTHONPATH=src python -c 'from pathlib import Path; from retention.environments.pusht import verify; print(verify(Path("evidence/pusht")))'
```

The verifier checks the archive checksum and compares its recomputed statistics to `reference.json`. The `feedback` section uses `dp_terminal` and `dp_dense` for final-only and mixed training. `mixed_start` compares estimators. `matched` compares supervision targets. Each paired entry is [difference, lower 95% endpoint, upper 95% endpoint]. Draws resample whole sibling families jointly across all fits. Feedback and estimator studies use 20,000 draws with seeds 7001 and 65433 respectively. The matched-target study and panel use 50,000 draws with seeds 20261126 and 20261204 respectively.

Each of 28 `baselines` rows gives [+6 MSE, +12 MSE]. The original release provides only per-seed means for first_frame, random_pair and pair_oracle. The other 25 rows use per-episode errors. Panel entries named “published” use access to the full history. Teachers and pair_oracle are privileged references. The supervised release and matched-target study independently replayed the predictor, so last digits may differ. The mixed-start study pairs world-model seeds 17, 29, 43 with selector seeds 113, 127, 149. The remaining studies use 17, 29, 43.

The compressed data contain no raw video. They include earlier and terminal losses, sufficient forecast statistics and frame choices for the paired studies. To regenerate the evidence, run `python evidence/pusht/export.py /path/to/runs` with the archived `pusht_exact_dp_all_clocks`, `acquisition_crossover_20261212`, `acquisition_mixed_start_20261213`, `matched_targets_20261210`, `pusht_baselines_20261204` and `pusht_cog_20261124` records. Full retraining additionally requires hidden-CoG trajectories, encoded features, world-model checkpoints, training recipes and prediction costs for alternative memories.

## Train a new selector on external data

Use the [shared training example](../motion/README.md#train-a-new-selector-on-external-data) with PushT horizons +6 and +12 and the same training-derived feature normalization for observed and predicted futures. Keep all three siblings of a family in one split. The T eligible items exclude the four recent frames. Keep those four frames and the known action sequence fixed when forecasting each pair and the full prefix. Use causal selector features and never feed the marker labels into retention.

For high-dimensional outputs, supply a deterministic `predict_pair(i, j)` in place of the dense array. It returns all N frozen forecasts of shape `[N,2,Dout]` for one chronological pair. This avoids storing all forecasts concurrently. Fitting still prices every eligible pair before optimization. For example, with external arrays and a predictor already loaded, extend the same configuration with sampled training.

```python
train = Forecasts(features, predict_pair, observed, full=full_history_forecast)
config["arms"]["sample"] = {"mode": "sampled", "objective": "mse", "paths": 16}
for name, run in fit_networks(train, config, seed=17):
    ids = greedy(run.policy, test.features).numpy()
    print(name, test.measure(ids)["mse"].mean())
```

For fitted value policies, additionally supply categorical `symbols[N,T]` and `alphabet_size` from the training codebook. Pass `{"objectives": ["mse", "imitation"], "continuations": {"future": {"continuation": "greedy"}}}` to `fit_values(train, config)`. Evaluate each policy with `test.measure(policy.select(test.symbols))`. The generic adapter supports terminal-query costs. Rebuilding historical mixed feedback also requires forecasts at every earlier clock and the original per-step trainer.
