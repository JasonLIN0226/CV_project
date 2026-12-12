# Motion v2: the exact-risk scorer on the readers' pool statistics (8 Dec 2026; exploratory)

Development version 4 of our deletion scorer on Motion v2. Training, scenes, readers and loss tables are those of
version 3 (`runs/motion_v2_exact_20261207`). What changes is what the scorer's learned part reads. Registered
validation is not read.

The same stats selector was also trained to imitate the full-history forecast and compared with write-once PaFu-KV on these check2 scene pairs. [Matched training-target comparison](../matched_targets_20261210/README.md)

## Why

Version 3 tied the attention policy on new scenes and fitted its training scenes (0.0052 against 0.0105), while a
hand rule on the readers' salience reached the cue pair on every split. Version 3's learned part reads frame and
action features (259 per candidate, 524 of context); the candidates' salience reaches the deletion logit only as
the fixed term −alpha · log salience. This run tests whether that input is what was missing.

## Declared before the first run

From the docstring of `scripts/train_scorer/motion_v2_exact_risk.py` and `configs/motion_v2/stats_risk.yaml`.

- **Arms.** `stats`: the learned part is an MLP of ten numbers about the pool (the three candidates' salience, its
  logarithm, and the two gaps in frames between neighbouring candidates; `motion_v2_exact.pool_statistics`) that
  gives the three deletion logits. `frames_stats`: version 3's frame residual plus the same term. Both start as the
  attention policy.
- **Unchanged from version 3:** the exact expected loss as the objective, fit scenes 0–511, seeds 17, 29, 43, 50
  epochs, batch 64, learning rate 1e-3, weight decay 0.01, width 256, the prior and greedy deployment.
- **Scenes.** check2 is scene pairs 1312–1823 (512 pairs): no model of these arms has seen them and no policy has
  been scored on them. Pairs 800–1311 stay in reserve; the dry runs take their stand-ins from them. Holdout
  (608–703) and check (704–799) were read by version 3 and are scored only to compare with it.
- **Primary:** the last checkpoint of `stats` against the attention policy on check2, paired by scene pair.
- **Secondary:** `stats` against the hand rule on check2; `frames_stats` against attention on check2; the
  dev-selected checkpoints.
- **Reading.** Both arms near the hand rule: the missing input was the cause. Only `stats`: the capacity spent on
  frame features is. `stats` ties attention: the diagnosis is wrong.
- **Gate.** A dry run of `stats` on a third of the fit and dev scenes (the scene pairs of encode shards 0–1), with
  the full run's number of optimiser steps, comes first. The full run starts only if its last checkpoint's dev loss
  is closer to the hand rule's than to attention's. Otherwise the recipe is revised on fit and dev scenes and check2
  stays unread.
- **Stops before training if** version 3's software checks fail, the batched pool statistics or `StatScorer`
  disagree with their single-state path, an untrained scorer of either arm is not the attention policy, or version
  2's dev and holdout numbers are not reproduced within 5%.

## How it is run (Torch, CPU)

`torch/generated/motion_v2_stats_20261208/submit.sh`: `preflight` (dry run) and `train`, one arm and one seed per
job, written to `parts/<arm>_seed<seed>/` and combined by `scripts/aggregate_results/motion_v2_exact_risk.py`.
`rescore` (added afterwards, see the last section) scores weights another run saved and trains nothing.

## Dry runs and the gate (8 Dec 2026)

Not measurements: one seed, a third of the fit and dev scenes (172 and 32 scene pairs), reserve scenes as stand-ins.
Records in `preflight_stats/` and `preflight_frames_stats/`.

- **Software checks passed** for both arms (jobs 25997783, 25997792): an untrained scorer keeps the attention
  policy's pairs on every dev episode, batched and single-state logits agree to 2e-6, the soft risk agrees with the
  recursion to 3e-7, and version 3's own checks pass.
- **Gate passed.** `stats`, 134 epochs (804 steps, the full run's 800): last checkpoint's dev loss 0.008448, against
  0.006698 for the hand rule and 0.011829 for attention (midpoint 0.009264).
- **Dev loss rises late.** It sits at the rule's 0.006698 from epoch 7 to epoch 22, then at 0.0084 to 0.0086. The
  last and the dev-selected (epoch 7) checkpoints differ on 4 of the 64 dev episodes.
- **Stand-ins do not show the rise.** On the 96 reserve scene pairs the dry run scored (never trained on), the last
  checkpoint is 0.008469: 0.002476 below attention (95% CI 0.000710 to 0.004197) and +0.000032 from the hand rule
  (−0.000044 to +0.000141), with the rule's final losses in 97.4% of episodes. The dev-selected checkpoint: 0.008482.
- **Fit.** On its 172 fit pairs the last checkpoint is 0.006832, 0.000360 below the hand rule (0.000021 to 0.000976).
- **`frames_stats`** after 2 epochs: dev 0.006705.

**Decision: run as declared, no amendment.** The gate passed and the last checkpoint matches the hand rule on scenes
it never saw, so the late rise on dev is read as four episodes of a small dev set. Written down at 09:10, five
minutes after the six jobs were submitted (25998744, 25998763, 25998775 for `stats`; 25998793, 25998807, 25998811
for `frames_stats`); no job had scored check2 by then.

**Reserve.** The dry runs read 96 of the reserve scene pairs (those between 804 and 1087 with index % 6 in {0, 1}).
The rest of 800–1311 is untouched.

## Results (exploratory)

Position MSE, mean of +3 and +6, three seeds, differences paired by scene pair with a 95% bootstrap interval that
resamples scene pairs. All six jobs finished (`stats` 15 to 17 min each, `frames_stats` 59 to 102 min);
`exact_risk.json` combines the six parts.

**Primary: `stats` beats the attention policy on check2.** Last checkpoint 0.006518 against 0.010799:
−0.004281 (−0.004945 to −0.003642), 512 scene pairs, lower on 65% of them. Per seed: 0.006527, 0.006578, 0.006450.

| scene pairs | attention | `stats`, last | `frames_stats`, last | hand rule | cue pair | best pair after the fact |
|---|---|---|---|---|---|---|
| fit, 0–511 | 0.010483 | 0.007131 | 0.005234 | 0.007286 | 0.007313 | 0.003087 |
| dev, 512–607 | 0.010388 | 0.006802 | 0.006897 | 0.006651 | 0.006545 | 0.002582 |
| holdout, 608–703 | 0.010813 | 0.006727 | 0.007741 | 0.006674 | 0.006655 | 0.002999 |
| check, 704–799 | 0.010200 | 0.006953 | 0.007407 | 0.006287 | 0.006726 | 0.002831 |
| **check2, 1312–1823** | 0.010799 | **0.006518** | 0.007517 | 0.006378 | 0.006388 | 0.002668 |

### First arm: `stats`

- **Against the hand rule (secondary):** +0.000140 on check2 (+0.000053 to +0.000246). The learned scorer ends 2%
  above the rule it was meant to recover; it keeps the cue pair in 95% of check2 episodes (first seed), the rule in
  99%. On check: +0.000666 (+0.000039 to +0.001732).
- **Dev-selected checkpoints** (epochs 3, 3, 33): check2 0.006403, −0.004396 from attention (−0.005072 to
  −0.003752) and +0.000024 from the hand rule (−0.000005 to +0.000063).
- **None of version 3's memorisation.** On its fit scenes the last checkpoint is 0.007131, 0.000156 below the hand
  rule (−0.000364 to +0.000007); on check2 it is 0.000140 above it, a shift of about 0.0003. Version 3 was at
  0.005191 on fit and 0.010721 on check.
- **Against version 3 on the same scenes** (check, last checkpoints of `stats` and `fit512`, same episodes and the
  same attention losses in both runs): −0.003767 (−0.004857 to −0.002641), lower on 81% of the 96 scene pairs.
- **Same choice as the rule.** The last checkpoint ends with the hand rule's final loss in 96.2% of check2 episodes
  (95.7, 95.4 and 97.6% by seed) and with the cue pair's in 96.1%; the attention policy does in 25.4%.
- **Scenes version 3 was scored on:** holdout −0.004087 from attention (−0.005685 to −0.002574); check −0.003247
  (−0.005208 to −0.001367).
- **Late drift on dev.** Seeds 17 and 29 sit at the cue pair's 0.006545 until about epoch 20 and end at 0.0069;
  seed 43 stays at 0.00654.

**Added at 09:35 on 8 Dec, before any `frames_stats` job had finished** (the three were at epochs 3 to 13 of 50).
The declared reading has no case for a `frames_stats` that beats attention but ends short of `stats`. What
separates "the missing input was the cause" from "the capacity spent on frame features is" is `frames_stats` minus
`stats` on check2, last checkpoints, paired by scene pair: an interval that includes zero is the first reading, one
that lies above zero the second. It was not written blind to the training logs: in the two jobs then past epoch 6,
`frames_stats`'s fit loss was already below the hand rule's (0.0057 to 0.0063 against 0.0073) and its dev loss at or
above it (0.0067 to 0.0073 against 0.0067). No check2 score of `frames_stats` existed.

### Second arm: `frames_stats`

- **Against attention on check2 (secondary):** 0.007517 against 0.010799: −0.003282 (−0.003948 to −0.002632), lower
  on 60% of the 512 scene pairs. Per seed: 0.007259, 0.007234, 0.008058.
- **Against `stats` on check2 (the separator):** +0.000999 (+0.000711 to +0.001287). By seed: +0.000731, +0.000656
  and +0.001608, each interval above zero. Against the hand rule: +0.001139 (+0.000876 to +0.001408).
- **It fits its training scenes as version 3 did.** Fit 0.005234, against version 3's 0.005191 (difference
  +0.000043, −0.000109 to +0.000194). That is 0.002053 below the hand rule on fit (−0.002552 to −0.001617) and
  0.001139 above it on check2.
- **It leaves the rule on a third of new episodes.** The last checkpoint ends with the hand rule's final loss in
  67.9% of check2 episodes (69.4, 72.5 and 61.8% by seed) and in 61.1% of fit episodes; `stats` in 96.2% and 96.1%.
- **Dev-selected checkpoints** (epochs 8, 32, 24): check2 0.006853, −0.003945 from attention (−0.004589 to
  −0.003323) and +0.000451 from `stats`'s dev-selected checkpoints (+0.000276 to +0.000641). Selecting on dev
  halves the cost and leaves it above zero.
- **Dev does not settle.** From epoch 5 on, its dev loss moves between 0.0060 and 0.0078 in every seed while its
  fit loss falls from 0.0068 to 0.0052. `stats` stays between 0.0065 and 0.0073.
- **Against version 3 on the same scenes** (check, last checkpoints of `frames_stats` and `fit512`; not declared):
  −0.003313 (−0.004280 to −0.002373), lower on 76% of the 96 scene pairs. Against `stats` on those 96 pairs:
  +0.000454 (−0.000611 to +0.001294).

## Reading

- **By the separator, the second reading.** `frames_stats` minus `stats` on check2 lies above zero: the capacity
  spent on frame features costs 0.0010 on new scenes, 0.0005 with dev-selected checkpoints.
- **The two-way split was too coarse.** The same arm shows the missing input was the larger part of why version 3
  tied attention. With version 3's frame residual kept and the pool statistics added, the scorer beats attention on
  check2 by 0.003282 and version 3 on check by 0.003313 (on check2, scored post hoc, by 0.002590; see below).
  Dropping the frame residual then gains 0.000999 more.
- **Supported:** the frame residual memorises as before (version 3's fit loss, and a third of new episodes off the
  rule). **Not supported:** that frame features carry no signal. These are 512 fit scene pairs, and the best pair
  after the fact (0.002668 on check2) is far below both arms and the rule.
- **Not tested:** hindsight labels with the pool statistics as input. With frame features as input, version 2 tied
  attention and version 3 stays within about 6% of it (above on check, below on check2, post hoc). No run shows that the
  exact expected loss is needed once the input is right.

## Post hoc: version 3 on check2

Not declared before the run. Written at 11:06 on 8 Dec, after both arms had been scored on check2 and before this
job was submitted: version 3's `fit512` weights (saved on 7 Dec, trained on scene pairs 0–511) are scored on check2
with `--score-checkpoints`, so that versions 3 and 4 are compared on the same 512 scene pairs. Nothing is trained or
selected. `fit1536` is not scored: it trained on the scenes of check2. The path is checked by its losses on fit,
dev, holdout and check, which must equal those version 3's run saved.

Job 26007783 (3 min), record in `rescored_fit512/`. The path reproduces version 3: the per-episode losses of the
last and dev-selected weights on fit, dev, holdout and check are identical to the saved ones, for all three seeds.

| check2, 512 scene pairs | loss | minus attention | minus version 3 |
|---|---|---|---|
| attention | 0.010799 | | |
| version 3 `fit512`, last | 0.010107 | −0.000692 (−0.001357 to −0.000035) | |
| `frames_stats`, last | 0.007517 | −0.003282 (−0.003948 to −0.002632) | −0.002590 (−0.003020 to −0.002161) |
| `stats`, last | 0.006518 | −0.004281 (−0.004945 to −0.003642) | −0.003589 (−0.004075 to −0.003122) |
| hand rule | 0.006378 | −0.004421 (−0.005096 to −0.003770) | |

- **Version 3 on check2:** 0.010107 (0.010043, 0.010161, 0.010118 by seed), 6% below attention with an interval that
  just excludes zero. On its own declared check (96 scene pairs) it was +0.000520 (−0.001337 to +0.002207). Its
  dev-selected weights: 0.009967, −0.000831 (−0.001501 to −0.000178).
- **It keeps what attention keeps.** The cue pair in 25% of check2 episodes (first seed), as attention does; the
  hand rule's final loss in 25.6%.
- **Both arms of version 4 are below it,** `stats` by 0.003589 and `frames_stats` by 0.002590, on 77% and 70% of
  the scene pairs.
