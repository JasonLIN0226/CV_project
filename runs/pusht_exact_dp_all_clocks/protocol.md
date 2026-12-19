# Exact sequential credit on PushT

The primary question is whether adding earlier forecast losses changes final-query accuracy when each selector controls its own future deletions. Both selectors are trained from scratch. This reuses the PushT validation data, so the comparison is exploratory.

## Objective

Let $q$ be the query clock. Four recent frames remain visible. At each $t=6,\dots,q$ the archived indices $i<j<t-4$ and the incoming index $t-4$ form a pool. A deletion $a$ leaves the sorted pair $m_a$. The scorer observes causal features of that pool and produces $\pi_\theta(a\mid t,i,j)$ by softmax. Let $L_t(m)$ be the frozen reader's standardized I-JEPA feature MSE against the observed future, averaged over +6 and +12. The reader also receives the future actions.

$$
V_{q+1}=0,\qquad
V_t(i,j)=\sum_a\pi_\theta(a\mid t,i,j)\big[w_t L_t(m_a)+V_{t+1}(m_a)\big],
\qquad J(\theta)=\mathbb E_{\mathrm{episode}}[V_6(0,1)].
$$

| Training target | Earlier $t<q$ | Final $t=q$ |
|---|---:|---:|
| Final only | 0 | 1 |
| Per step | $1/[2(q-6)]$ | 1/2 |

For a single decision at $q=6$, both assign weight 1 to the final query. Both arms differentiate the entire recursion at every update. Every action at every reachable pair enters the expectation, weighted by the probability of reaching that pair. A loss at clock $t$ can therefore affect any decision through $t$. Equal downstream costs can still give zero advantage. Past choices with the same clock and pair have identical continuations on a fixed episode, so they share one value. The expectation is exact for the stochastic selector on recorded trajectories. Greedy deployment is evaluated separately.

## Comparison

- v5c includes distractor dots. v5b is clean. Each variant has 960 training families and 32 validation families, with three center-of-gravity siblings each. Use all 2,880 training episodes and all 96 validation episodes. Seeds are 17, 29 and 43.
- Pair arms by reader checkpoint, causal 256-wide scorer, initialization, training order, memory budget, forecast tables, optimizer and greedy readout. Each arm uses 30 epochs, 64 episodes per update, AdamW with learning rate 0.001, weight decay 0.0001, and gradient norm clipped at 1. Report the last checkpoint. No gate or cue label is used in selector training. The original forecast reader was trained with cue-selected histories.
- Primary outcome is greedy final-query MSE. Report earlier MSE averaged within episode, the 50/50 objective, both forecast horizons and retention of at least one annotated cue frame. Score the stochastic policy separately to measure differences from greedy deployment. Estimate paired differences with 20,000 bootstrap draws over families, averaging the three seeds and three siblings within family. The interval is conditional on these seeds.
- Secondary control fits soft labels from a single improvement under the released frozen selector. It trains on one shared sampled prefix at **every** clock in each episode, integrating all later choices under the released policy. Compare with the [earlier sampled-clock and fixed-survivor runs](../pusht_feedback_20261211/README.md). The secondary control changes the number of optimizer updates relative to sampled clocks because it keeps epochs fixed. Differences between training recipes cannot isolate a single cause.
- [Training](../../scripts/train_scorer/pusht_exact_dp.py) · [Control](../../scripts/train_scorer/pusht_all_clocks.py) · [Evaluation](../../scripts/evaluate/pusht_exact_dp.py) · [Verification](../../tests/pusht/test_pusht_exact_dp.py) · [Aggregation](../../scripts/aggregate_results/pusht_exact_dp.py)

## Reproduction

Use the [Torch launcher](../../torch/pusht_feedback.sbatch) on array indices 0–5 with the existing feedback packs and pair tables. Run the `exact` stage for training and then `score-dp --group dp` for evaluation. For the control, use `one-step` then `score-dp --group one`. Checkpoints and resume files live under each seed's scratch directory in `exact_all_clocks/`. Each group writes its own validation JSON. After the survival stage below, aggregate with `python -m scripts.aggregate_results.pusht_exact_dp` from the repository root.

## What a successful push would require

For a fixed planner and a memory policy $\pi$, let $\tau$ be a closed-loop trajectory. The task objective is $\max_\pi \Pr_\pi(\tau\text{ succeeds})$. To see what this requires from forecasts at a single decision, let $Q(h,a)$ denote success probability given full history $h$, action $a$ and a specified continuation controller. Let $\hat Q(m,a)$ be the model estimate from retained memory $m$, and $\hat a=\arg\max_a\hat Q(m,a)$. The local decision regret is

$$
R(h,m)=\max_a Q(h,a)-Q(h,\hat a)
\ \le\ 2\max_a|\hat Q(m,a)-Q(h,a)|.
$$

The bound follows by adding and subtracting the two estimated values and using optimality of $\hat a$ under the estimates. Correct action ranking can yield zero regret even when predicted images are imperfect. The local comparison holds the continuation fixed. Evaluating a changing controller requires its actual closed-loop distribution. The present recorded episodes only show outcomes for the logged push. The measured MSE does not estimate success on alternative pushes.

## Credit and survival diagnostics

These analyses use cue annotations after training. They never influence the selector inputs, forecast tables or parameter updates.

1. [Trace](../../scripts/evaluate/pusht_dp_trace.py) the actual greedy memory at every clock and verify terminal pairs against the evaluation. Use the original 96 × 96 observations of the first validation family. In the [replay](../../scripts/visualize/pusht_memory.py), a frame leaves the four-frame recent window at $t=k+4$. The final query is frame 52. Subsequent frames are observations of the outcome. No further memory decisions are made.
2. [Decompose](../../scripts/evaluate/pusht_cue_credit.py) all three actions at the arrival of each cue on the displayed greedy path. The final column of the cost decomposition is the expected terminal MSE. The earlier contribution starts at the current clock and uses the full episode denominator $q-6$. Omitted prior errors are identical for all actions at this state.
3. [Measure survival](../../scripts/evaluate/pusht_survival.py) under each learned stochastic policy and, for the control, the released policy at seed 17. First compute the unconditional probability of retaining a cue at the query, starting at frame 6. Then standardize the decision state across episodes. At the last cue arrival $k+4$, use pool $\{0,1,k\}$. Frames 0 and 1 precede every cue. Compare keeping the cue (equal average of retaining $\{0,k\}$ and $\{1,k\}$) against retaining $\{0,1\}$. Continue under the policy. In a separate intervention mask future deletions of frame $k$ and renormalize the remaining probabilities. Other frames can still change. The forced continuation is a diagnostic with privileged information. The standardized pool may have low occupancy and these estimates are distinct from overall deployment metrics.
4. Report $B$ as the **decrease** in terminal error and $C$ as the **increase** in the earlier contribution when retaining the cue. The mixed gain is $(B-C)/2$. Count a strict benefit when the relevant difference exceeds numerical tolerance. The control uses the released stochastic policy for its future decisions. Exact training uses each learned stochastic policy.

Run `survival --group dp` for all six training pairs before aggregation. Run `survival --group one` for the seed-17 control at indices 0 and 3. For playback, run `trace-dp` after scoring, then `audit-dp` with the same group. Select the group with `--group dp` or `--group one`. To render, run `python scripts/visualize/pusht_memory.py --group dp --version v5b --sibling 1` on the Mac with the synced trace and RGB archive.
