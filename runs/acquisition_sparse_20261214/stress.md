# PushT sparse memory scaling on repeated tensors

**This measures computation only.** The two training records were repeated to exercise longer memory streams. The synthetic joins break physical continuity. No new trajectories were collected, no weights changed and no validation data were used.

At 50 decisions, 30 direct passes would require 48,000 forecasts for the two streams, slightly more than the 46,850 forecasts in a reusable table. At 400 decisions, 30 direct passes would require only 1.77% of that length's table. Across the five lengths, sharing repeated forecasts removed 40.9% to 44.0% of calls in one pass. This reduction did not consistently reduce the process memory peak.

| Decisions per stream | All pairs once | Direct per pass | Distinct per pass | 30 direct passes / all pairs once | Time in ms, direct / distinct | Peak RSS in MiB, direct / distinct |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 6,550 | 800 | 448 | 3.664 | 42.1 / 39.7 | 327.2 / 308.2 |
| 50 | 46,850 | 1,600 | 946 | 1.025 | 66.9 / 92.9 | 445.0 / 418.7 |
| 100 | 353,700 | 3,200 | 1,860 | 0.271 | 113.1 / 109.4 | 659.5 / 600.7 |
| 200 | 2,747,400 | 6,400 | 3,695 | 0.070 | 236.7 / 242.6 | 910.4 / 748.5 |
| 400 | 21,654,800 | 12,800 | 7,470 | 0.018 | 507.9 / 413.3 | 1,291.4 / 1,474.5 |

For two streams and 16 paths each, direct sampling evaluates **32T** post-decision memories per pass. At decision j the feasible memories are pairs among j + 2 past items. The full table contains **2 × (choose(T + 3, 3) − 1)** rows, counted analytically without constructing it. Both sparse modes evaluate the recent backbone on 2T rows. The 30-pass column compares the direct count with a single perfectly reusable table. It is arithmetic, with no assumption that a changing policy would repeat the same fraction of duplicate visits.

Both modes used identical draws and sampled log probabilities. The largest absolute difference in the selector gradient was 0. All gradients were finite and nonzero. Exact duplicates share an episode, query clock and both slot indices. Every path still contributes to the gradient.

## Measurement

- Frozen A6 reader 17, v5b training rows [0, 2879] with [45, 50] recorded decisions, two historical slots, cold selector seed 113, tape seed 51113. Each length uses a prefix of the same draws. After six initial clocks, projected observations, actions and future labels cycle over each row's valid query clocks. The longer synthetic streams allow greater memory ages than the original episodes.
- Each timing is the median of three single-thread CPU forward and backward calls after one warm-up, using the same batch each time. Each includes sampling, frozen prediction, mixed returns, leave-one-out baseline and backpropagation. Data loading, gradient clearing, optimizer updates and consistency checks are excluded.
- A fresh process measures each length and mode. Its peak resident memory includes Python, PyTorch, the selected tensors, model and allocator overhead. The full training bank stays in the parent process. These measurements cannot establish memory or speed savings over dense execution or H200 performance.

[Protocol](protocol.md) · [Counts, hashes and timings](stress.json) · [Reproduction script](../../scripts/aggregate_results/acquisition_sparse_stress.py)

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_stress.py
```
