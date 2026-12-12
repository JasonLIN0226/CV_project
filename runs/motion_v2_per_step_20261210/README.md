# Motion v2 · Forecast feedback after every eviction

## Results on check2

The 50/50 objective slightly worsened the forecast after occlusion and produced no detectable reduction in average error across the episode. All three seeds had higher MSE at the original query.

| Forecasts scored | Final-only training | Per-step training | Per-step minus final-only [95% interval] |
|---|---:|---:|---:|
| All decision clocks | 0.014294 | 0.014329 | +0.000035 [-0.000045, +0.000119] |
| Original query after occlusion | 0.006518 | 0.006653 | +0.000134 [+0.000024, +0.000260] |
| Earlier decision clocks | 0.014676 | 0.014706 | +0.000030 [-0.000051, +0.000114] |
| Earlier clocks with four occluded recent frames | 0.005978 | 0.006099 | +0.000122 [+0.000032, +0.000229] |
| 50/50 training objective at greedy deployment | 0.010597 | 0.010679 | +0.000082 [-0.000002, +0.000176] |

Both cue frames survived to the final query in **96.13%** of final-only runs and **94.66%** of per-step runs, a change of **−1.46 percentage points** [−2.38, −0.59]. The selectors kept the identical final pair in **96.61%** of paired episode/seed runs. Errors are identical when the final frames match, so the entire terminal difference came from the other 3.39%.

Of 3,072 paired episode/seed runs, 73 kept both cues only under terminal training and 28 kept them only under per-step training. Those two groups contributed +0.000167 and −0.000034, respectively, to the overall +0.000134 MSE change. The 91 runs where neither retained the cue pair contributed +0.000001. This is a descriptive decomposition of the terminal gap.

Each selector issued 21,098 forecasts per seed on check2. Offline, final-only supervision used 251,598 two-frame forecasts per reader over the fit episodes. Per-step training added 1,806,806, for 8.18 times as many total training forecasts per reader. The original control reproduced every archived final pair and loss, and fresh reader replay differed from the cached terminal costs by at most 0.000000042 MSE.

[Paired results, horizons and individual seeds](summary.json) · [Per-clock losses and retained pairs](check2.npz) · [Matched continuation experiment](../motion_v2_continuation_20261210/README.md)

## Matched comparison

Do forecasts made throughout an episode teach a two-frame memory selector to retain information needed after occlusion? The comparison uses the original final-query checkpoint and a new fit with the same frozen readers, selector, data, initialization seeds (17, 29, 43), normalization, optimizer, 50 epochs and greedy deployment. Training uses scene pairs 0–511. Check2 contains 512 previously analyzed scene pairs (1312–1823), with two sibling trajectories each. This is an exploratory comparison.

After the eviction at clock $t$, let $L_t$ be the mean position MSE for forecasts made from the surviving pair and four recent frames, at horizons +3 and +6, averaged over the same three readers. The simulator records true positions even while the object is hidden. Both arms use those positions for supervision and evaluation. All alternative memory paths follow the same recorded physical trajectory.

| Training objective | Loss on an episode with original query $q$ |
|---|---|
| Final query only | $L_q$ |
| Per-step feedback | $0.5 L_q + 0.5\,\sum_{t=6}^{q-1} L_t/(q-6)$ |

Clock 6 is the first clock with an eviction choice. The selector receives only current causal inputs. Its exact policy loss averages over its own future evictions. The original terminal tables and full training schedule are reused. Per-step training additionally prices every feasible retained pair at each earlier clock. During evaluation each policy issues the same number of forecasts per episode.

## Evaluation

The two outcome measures are mean MSE across all decision clocks (equal weight per episode) and MSE at the original post-occlusion query. We also record earlier-only MSE, the 50/50 objective, both-cue retention at the original query, and earlier clocks whose four recent frames all follow the last visible object frame. Each interval resamples 512 scene pairs with replacement 10,000 times after averaging siblings, forecast horizons and the three matched seeds. Differences are per-step minus final-only. Negative MSE differences favor per-step feedback.

The theory defines the weighted query objective on page 1 and gives its exact recursion on page 13. Each intermediate loss here is attached to the forecast made with the updated memory, even when its target becomes available several steps later. [Theory PDF](../../output/pdf/budgeted-memory-world-models-theory-expanded-with-section-23.pdf)

The [Torch submission script](../../torch/submit_motion_v2_per_step.sh) reproduces the table generation, three fits and paired evaluation from the frozen study assets.
