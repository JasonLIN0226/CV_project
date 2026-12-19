# Conditional local replication of exact versus sampled credit

The [H200 study](../acquisition_sampled_20261213/protocol.md) is primary. At 5:53 p.m. on December 13 all six sampled tasks were waiting for an H200. Slurm estimated a 1:02 a.m. start. This plan precedes any sampled Mac fits. The exact H200 panel and two Mac random-start target comparisons were visible.

## Trigger

Finish the [ongoing Mac target replication](../acquisition_learned_mac_20261213/protocol.md) first. If the full H200 sampled report passes verification before local sampled fitting starts, skip the additional training. Otherwise use the Apple GPU to repeat the cold-start, mixed feedback comparison on distractors, in the same order 29/127, 43/149, 17/113. Finish all three once fitting begins, regardless of estimates. This checks the implementation on the same development families. Never substitute Mac outputs into the H200 panel. No new simulator data or reserved evaluations.

## Fixed comparison

For each seed reuse the Mac observed-future exact fit. Restore the same frozen A6 world model and projection. Use the same 2,880 training trajectories, all 138,393 query times and the observed-future table of 60,455,316 legal pairs. Require the same random start, 329,985 parameters, order, full set of padded logits from the factorized Mac scorer, optimizer, fixed temperature one, norm clipping at one, and 1,350 updates. Match selector linear compute in training updates. Count all table construction, sampling and verification separately. Use only two retained frames, four recent frames and the identical causal feature set. Do not read development or cue labels during training.

Replace the exact gradient with the [16-path estimator](../../scripts/train_scorer/acquisition_sampled.py) under the current policy. Generate independent uniforms on the CPU with selector seed plus 51,000, and send the random tape to the GPU. Use a leave-one-out baseline and weighted return-to-go. A synthetic calculation must recover the exact gradient when all paths of a tiny example are integrated. Check Mac loss and gradients against CPU on the same sample and reject unsupported GPU operations. Keep the last checkpoint. After training, evaluate greedy deployment and stochastic final risk on CPU. Charge zero forecasts for making each eviction.

## Decision

Use greedy mixed error on distractors, exact minus sampled. Negative upper 95% endpoint favors exact credit. Positive lower endpoint favors sampled credit. Otherwise the contrast is unresolved. Report greedy earlier, greedy final and stochastic final MSE separately. Each forecast averages standardized +6 and +12 feature errors. Mixed error weights the final and mean earlier predictions equally. Average fitted seed pairs and all three siblings within each of the 32 physical families. Use 20,000 common paired family draws with seed 65433 for unadjusted 95% percentile intervals conditional on these fits. Reproduce the recorded final losses from each saved pair. Report implementation differences and do not pool with the H200 study.
