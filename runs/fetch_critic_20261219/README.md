# Does accounting for future memory decisions improve physical success?

**Yes in this two-byte task.** A learned estimate of what a retained pair will be worth after later evictions achieved **73.73%** success. Assuming that pair would stay fixed achieved **50.34%**. The best neural alternative scored **61.50%**. A task-specific peak rule scored **76.12%**, so a claim of overall superiority would be too strong.

[Method and equations](method.md) · [Protocol](protocol.md) · [Locked choices](lock.json) · [All results and intervals](results.json) · [Costs](timing.md) · [Reproduction](reproduction.md)

![Task success and paired differences](comparison.png)

## What the robot does

In a modified FetchSlide-v4 MuJoCo environment the arm tests eight near and eight far pucks. Each measurement becomes a one-byte token containing its address and a quantized travel/impulse response. The policy keeps two tokens, evicting one at each of 14 writes. The frozen world model forecasts success for each possible load based on those two tokens. The robot chooses one of the 64 loads. Both pucks have to travel within 30 mm of their respective targets, 280 mm and 170 mm along the launch axis, at 1.04 seconds with contact and no violation. Loading is external and the same servo stroke follows each decision.

We used 48 training setups, 64 development setups and **64 fresh test setups**. All arms saw the same inventories and physical alternatives. Every test setup contributed 128 inventories. Those 8,192 decisions share physical setups, so the uncertainty calculation has 64 independent units. The paired 95% intervals resample setups 20,000 times, preserving all inventories and the three fixed neural seeds. They describe setup variation given these trained policies.

## Two prespecified comparisons

| Comparator | Success | Advantage of fitted future regret in points | Paired 95% interval |
|---|---:|---:|---:|
| Same fitted estimator with fixed survivors | 50.34% | +23.39 | +20.67 to +26.01 |
| Strongest neural policy on development, full-history imitation | 61.50% | +12.23 | +10.55 to +13.84 |

Both lower bounds exceeded zero. Our policy succeeded on 6,040 of 8,192 decisions. With fixed survivors it succeeded on 4,124. Only the future-aware policy succeeded on 2,874 and only the fixed policy on 958. Each primary contrast favored the proposed policy on 61 of the 64 setups. The best neural objective was also the strongest on test. Its three individual fits scored 64.14%, 58.72% and 61.65%. A secondary simultaneous 95% bootstrap band over all 15 neural comparisons has a worst lower endpoint of +9.23 points.

**The cleanest contribution is the first comparison.** Both policies learn from the same physical regret labels with identical features, time-indexed tables, decoder, tie rule, memory and deployment operations. The only change is how the training labels account for later evictions. The neural comparison also changes function class, input encoding and fitting algorithm. Treat it as a comparison of deployable systems. The full-history imitation target is inspired by Learning-to-Memorize. It reproduces one training objective on the shared task, without reproducing the published video pipeline.

## Why later decisions matter

During the first eight writes only near pucks have been seen. Scoring a near pair as a final memory ignores the chance that a later far puck will work well with one of those near pucks. We fit the cost of what happens after the policy has actually handled the later observations. This lets an early write earn credit for retaining a compatible option.

The final memory held one record from each side on **97.88%** of trials versus **76.05%** with fixed labels. The planner had a unique best command on **89.38%** versus **74.33%**. These are descriptive mechanisms. The matched fixed-label comparison identifies the combined effect of changing credit assignment. The fitted policy needed the unseen-cell fallback on 100 of 344,064 candidate value lookups.

## Other results and limits

| Training signal in the same fitted value class | Fixed pair | Greedy continuation | KL-regularized continuation |
|---|---:|---:|---:|
| Physical decision regret | 50.34% | **73.73%** | 72.94% |
| Forecast MSE | 10.08% | 9.85% | 9.74% |
| Full-history forecast imitation | 10.38% | 11.41% | 10.10% |
| Action rank disagreement | 13.61% | 13.20% | 13.70% |

The other fitted targets frequently produced indistinguishable best commands. For example the future MSE policy tied at the maximum on 99.28% of decisions. Their poor performance is specific to this estimator. Neural imitation was competitive. The [independent neural experiment](../fetch_learned_20261219/README.md) found that exact policy gradient on regret beat forecast MSE by 1.56 points and **lost** to imitation by 1.71 points. Four-path training saved 60% of selector training MACs and failed the two-point success margin. The strongest result here belongs to offline fitted value learning over every feasible retained pair. It does not establish superiority for sampled policy gradients or a scalable solution for arbitrarily large budgets.

The coverage rule chosen on development scored 72.11% (difference +1.62 [−1.44, +4.76]). The independent-arrival planner scored 75.32% (−1.59 [−2.65, −0.51]). The peak rule scored 76.12% (−2.39 [−4.16, −0.55]). Peak uses each near part's highest forecast across possible far parts, then a hand-set threshold of 0.5 during the far stream. These are deployable controls with the same world model. Full history reached 92.79% and no history 7.84%. The learned rule has room to improve.

**Latency.** The compiled value table used 0.086 µs per command on nonrepeated development streams versus 5.943 µs for neural imitation. That is about 69× faster for selection plus decoding. Comparable lookup rules were equally fast. Static policy storage was slightly larger for the table. This timing excludes sensing and robot motion. [Measurements](timing.md)

**Evidence boundary.** The world model is a frozen empirical success table fitted on training data. Training has counterfactual outcomes for all loads. This is a single physical commitment in simulation. It does not demonstrate repeated replanning, transfer to pretrained visual models, success on the native FetchSlide benchmark or a lead on RoboMemArena. [RoboMemArena screening](../arena_physics_20261219/README.md)

## Validation

The two studies were sealed before the first test was scored. No test setup was used for training or choosing the comparator. The second bank contained 16,384 executed joint deliveries, 2,048 calibration probes, 128 repeats and zero exclusions. We independently reran the first inventory of all 64 setups from fresh probes. All 320 commands from the two primary table policies and three imitation fits, all retained bytes, and all resulting outcomes matched. We executed 201 distinct launches and 1,024 probes for that check. Identical commands were executed once per setup. These are verification runs only.

[Physical receipt](physical_receipt.json) · [Live execution checks](physical_verification.json) · [All decisions](actions.npz) · [Diagnostics](diagnostics.json) · [Independent interval audit](verify_results.py)
