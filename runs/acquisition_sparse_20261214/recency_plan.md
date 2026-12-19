# Causal reservation of the latest eligible observation

This exploratory deployment change follows the [post hoc slot swaps](slots_paired.md) and [frozen control study](baselines_plan.md). Both earlier findings were known. No additional training, tuning, evaluation families or physical claims.

At clock t, the frame at t − 4 leaves the four-frame recent window. Reserve it as the second historical slot unconditionally. At each overflow choose the other slot from the two previous residents. The write-once adaptation compares the two stored scores. The rescoring adaptation computes its usual softmax over the full three-candidate pool, including the arrival, before comparing the two previous residents. Both evict the lower-scoring resident, breaking ties by evicting the older one. The losing observation cannot be retrieved. Marker timing, actions, episode identity, future observations and query time are unavailable to the salience heads.

The simulator of this rule passes one feature and its incoming action at a time. Carry the action for use by the frozen reader only. Check each transition, the original unconstrained terminal pairs against the archived outputs, slot contents against the final indices and the common A6 forecast against the original observed-future errors. A causal implementation holds two old frame records, four recent records and the incoming observation at update time. The write-once head additionally stores two float32 scores. Rescoring keeps no persistent score and recomputes three per overflow. Retain the exact scoring workload of each original adaptation. Report logical head calls and rows. Compare frame budgets without claiming identical compute or byte budgets across methods.

Use all 96 v5c development histories and three fitted pairs. The main setting is 192 additional changing decisions. Also report native length and 192 additional stationary decisions. Compare each deployment change against its original version, random and mixed-supervised four-path sparse policies and exact-DP mixed full-prefix imitation from both starts. Include the mixed-supervised 16-path sparse policy in the full stage. All models remain frozen. Neither the choice of a historical slot nor inclusion of an episode depends on marker annotations or the outcome.

Report final standardized MSE at +6 and +12, their mean, and the frequencies of zero, one and two marked slots. Compute paired changes as the modified policy minus each comparator. Average each family's three siblings and three fits before the same 20,000 paired family draws at seed 65433. Use percentile intervals conditional on fitted weights without multiplicity correction. This comparison is across all episodes, unlike the earlier conditional swap.

Run after the [baseline evaluation](baselines_plan.md) for the same stage. Replace `paired` with `all` for the H200 extension.

~~~sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_recency.py --stage paired
~~~
