# Motion v2: our scorer trained on its exact expected loss (7–8 Dec 2026; exploratory)

Development version 3 of our deletion scorer on Motion v2. Scorer, inputs, frozen readers, loss tables and fresh
scenes are those of version 2 (`runs/motion_v2_fresh_20261125` on branch `motion-v2/clean-rerun`, which tied the
attention policy). What changes is the training signal: the exact expected final loss of the scorer's own
decisions, computed by dynamic programming over every reachable memory
(`src/bounded_memory/methods/deletion_cost/motion_v2_exact.py`), with no teacher, label temperature or hindsight
minimum. Registered validation is not read.

## Declared before the first training run

From the docstring of `scripts/train_scorer/motion_v2_exact_risk.py` and `configs/motion_v2/exact_risk.yaml`.

- **Scenes** (fresh scene pairs): 0–511 fit, 512–607 dev, 608–703 version 2's holdout (seen once before, scored only
  to compare with version 2), 704–799 this run's check, 800–1823 extra fit scenes.
- **Arms:** `fit512` (the scenes version 2 trained on) and `fit1536` (plus the extra fit scenes). Seeds 17, 29, 43;
  50 epochs; nothing else differs.
- **Primary:** the last checkpoint of `fit512` against the attention policy on the check scenes, paired by scene pair.
  **Secondary:** the dev-selected checkpoint, and `fit1536`.
- **Controls:** attention; the cue pair and the best pair after the fact (both read hidden fields); a hand rule from
  observable salience alone (when all three candidates are salient, drop the middle one; threshold chosen on fit).
- **Stops before training if** the batched code disagrees with version 2's single-state code, or the attention policy
  and the best pair do not reproduce version 2's dev and holdout numbers within 5%.

## Why version 2's labels were the suspect (post hoc, on archived decisions)

- `label_targets.json`: on 405 informative pairs of decisions with identical inputs (sibling episodes, registered
  validation), the registered soft label ranks the costlier deletion first in 13.8% (41.7% with per-state
  standardisation).
- `attention_separation.json`: on the 192 validation episodes the cue pair beats the attention policy's pair by
  0.0031 at +3 (95% interval 0.0018 to 0.0045); attention keeps the cue pair in 68 episodes. The best pair after
  the fact holds a frame recorded after the ball was hidden in 24.5% of episodes.

## How it was run (Torch)

| Step | Jobs | Device | Note |
|---|---|---|---|
| Scenes | 25968912 | CPU | 1,824 scene pairs, 3,648 episodes |
| Features and loss tables, shards 0–1 | 25969729_0, _1 | L40S | 608 episodes each, 12 and 9 minutes |
| Features and loss tables, shards 2–5 | 25989184_2 … _5 | CPU, 8 cores each | same float32 recipe; started 05:22 on 8 Dec |
| Dry run | 25989082 | CPU | `preflight/`; see below |
| Training | 25989552, 25989561, 25989571 (`fit512`, seeds 17, 29, 43); 25989574, 25989582, 25989595 (`fit1536`) | CPU, 8 cores each | one arm and one seed per job, written to `parts/`; 41 to 74 minutes (`fit512`), 79 to 95 (`fit1536`) |

The GPU twins of shards 2–5 and the GPU training job (25969729_2 … _5, 25969730) waited 5.7 hours with a scheduler
estimate of 19:00–22:45 and were cancelled once the CPU shards were running at about 25 episodes a minute. Features
of shards 0–1 and 2–5 therefore differ at float level; each split holds both kinds in the same proportion, and the
scorer and the attention policy are scored on the same features and tables. A training step takes 2 to 6 s on
8 CPU cores, so the six trainings run as six jobs and `scripts/aggregate_results/motion_v2_exact_risk.py` puts
them together (`tests/motion_v2/test_exact_risk.py` checks that this gives exactly the numbers of one joint run).

**Dry run** (`--preflight`; a software and timing check, not a measurement). The training script on the scene pairs
of shards 0–1 (172 fit, 32 dev), one seed, two epochs, no holdout or check scene read. On the 64 dev episodes the
batched greedy policy kept the same pair as version 2's rollout in every episode, the batched logits matched the
single-state path to 1e-6, and the exact risk matched plain recursion to 3e-7. It also showed the hand rule keeping
the cue pair in all 64 dev episodes (0.0067 against attention's 0.0118, mean of +3 and +6); the full run measures
this on all dev, holdout and check scenes.

## Results (exploratory)

`exact_risk.json`, combined from `parts/<arm>_seed<seed>/` by `scripts/aggregate_results/motion_v2_exact_risk.py`.
Position MSE, mean of +3 and +6; three scorer seeds; differences from the attention policy are paired by scene pair
with a 95% bootstrap interval. Both gates passed: 0 of 192 dev episodes differ from version 2's rollout, and version
2's four numbers are reproduced (largest difference 0.7%).

**Primary: a tie.** The last checkpoint of `fit512` on the check scenes is 0.0107 against 0.0102 for attention:
+0.0005 (−0.0013 to +0.0022, 96 scene pairs). Each seed is above attention (0.0106, 0.0104, 0.0111). The dev-selected
checkpoint is also a tie: 0.0100, −0.0002 (−0.0019 to +0.0014).

| Scenes | Attention | Scorer (last) | minus attention | Hand rule | minus attention | Cue pair | Best pair after the fact |
|---|---|---|---|---|---|---|---|
| fit, 512 pairs | 0.0105 | 0.0052 | −0.0053 (−0.0059 to −0.0047) | 0.0073 | −0.0032 (−0.0038 to −0.0026) | 0.0073 | 0.0031 |
| dev, 96 | 0.0104 | 0.0106 | +0.0002 (−0.0014 to +0.0017) | 0.0067 | −0.0037 (−0.0056 to −0.0018) | 0.0065 | 0.0026 |
| holdout, 96 (seen once before) | 0.0108 | 0.0096 | −0.0012 (−0.0028 to +0.0003) | 0.0067 | −0.0041 (−0.0057 to −0.0026) | 0.0067 | 0.0030 |
| **check, 96** | 0.0102 | 0.0107 | +0.0005 (−0.0013 to +0.0022) | 0.0063 | −0.0039 (−0.0056 to −0.0023) | 0.0067 | 0.0028 |

**What it shows.**

- **The training signal works and the scorer does not generalise.** On its fit scenes the scorer is at 0.0052, half
  of attention and below the cue pair (0.0073), which a causal policy reaches only by knowing the scene. Its final
  pair is the best pair after the fact in 32% of fit episodes and 12% of check episodes (attention: 13% and 12%). On
  the check scenes it changes attention's final pair in 70% of episodes and gains nothing on average.
- **No checkpoint is good.** The lowest dev loss among the 51 checkpoints of a seed is 0.0098 to 0.0101 (epochs 37,
  14, 18). Selection or early stopping would not have helped.
- **The cue pair is reachable causally.** The hand rule (a declared control; threshold 0.10 chosen on the fit scenes,
  the lowest value of its grid, which was not extended) keeps the cue pair in 98–99% of episodes on every split,
  against 25–28% for attention, and is 0.0039 below attention on the check scenes. The scorer is 0.0044 above the
  rule there (0.0034 to 0.0055).
- **The scorer cannot see what the rule uses.** `ScorerV2`'s learned part reads frame and action features (259 per
  candidate, 524 of context). The candidates' salience enters the deletion logit only as the fixed term
  −alpha · log salience (`motion_v2_exact.stage_logits`), so "all three candidates are salient" is not an input.
- **Three times the scenes change nothing.** `fit1536` (1,536 fit scene pairs) on the check scenes: 0.0102, a difference of 0.0000
  (−0.0018 to +0.0017); its dev-selected checkpoint: +0.0007 (−0.0008 to +0.0022). On scene pairs 0–511, which it
  trained on, it is at 0.0056.

**Follow-up:** `runs/motion_v2_stats_20261208` gives the scorer's learned part the readers' salience and the frame
gaps of the pool, with the same training, and scores it on scenes not used here.
