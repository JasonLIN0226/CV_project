# Train-only replay of sampled PushT memory decisions

[Audit script](../../scripts/aggregate_results/acquisition_sparse_audit.py) · [Input hashes and discrepancies](audit.json) · [Method](method.md) · [Protocol](protocol.md)

**The independent replay agrees with the sparse implementation.** Each sampled decision received its own path's later prediction errors, after subtracting the mean remaining cost from the other paths. Sharing identical forecasts preserved the gradient contributions of repeated visits.

The audit used clean v5b training rows 0, 24 and 33, with 45, 51 and 48 active decisions. The world model used seed 17 and the untrained selector used seed 113. The original training guard stayed enabled. Only the training inputs, training clock targets, output bases and frozen world model were opened as tensors. No development examples, exhaustive tables or optimizer steps were used.

| Replay | Active decisions | Requested forecasts | Evaluated forecasts | Recent model rows | Relative gradient error |
|---|---:|---:|---:|---:|---:|
| Four paths, mixed | 576 | 576 | 495 | 144 | 2.90 × 10⁻⁶ |
| Four paths, mixed, no merging | 576 | 576 | 576 | 144 | 2.90 × 10⁻⁶ |
| Sixteen paths, mixed | 2,304 | 2,304 | 1,321 | 144 | 3.36 × 10⁻⁶ |
| Sixteen paths, mixed, no merging | 2,304 | 2,304 | 2,304 | 144 | 3.36 × 10⁻⁶ |
| Four paths, terminal only | 576 | 12 | 12 | 3 | 2.26 × 10⁻⁶ |
| Greedy, every clock | 144 | 144 | 144 | 144 | — |

## What was checked

1. A direct loop walked each trajectory separately using the same fixed uniform draws. It rebuilt selector inputs from observations and previous actions, removed a chosen item from a list, and assembled the world model's recent context, retained records and recorded action plan. Every pair submitted for forecasting matched exactly, including every greedy clock. Logged action probabilities agreed within 1.67 × 10⁻⁷ in log space.
2. The reference decoded predicted coefficients into the 5,120-dimensional feature basis in double precision. The available target projection and squared norm suffice to evaluate squared error without the saved Gram matrix. The +6 and +12 errors agreed within 3.40 × 10⁻⁷. This checks the arithmetic given the archived target statistics. It does not independently regenerate the original features.
3. Direct sums over future clocks gave the cost-to-go at each decision. The mixed objective assigns half to the last clock and divides the other half equally among earlier clocks. The terminal check assigns all weight to the last clock. All suffix sums agreed within 1.65 × 10⁻⁷. These are realized sample returns. Their conditional expectation over continuations is a separate quantity.
4. For each path, the reference averaged the differences between its remaining cost and each other path's remaining cost. Multiplying this contrast by the chosen action's one-hot vector minus its probability vector, then dividing by the number of rows and paths, gives the gradient with respect to the three logits. Backpropagating this vector through the selector gave the relative Euclidean errors above. The largest absolute discrepancy in a parameter gradient was 9.75 × 10⁻⁹. The training loss and surrogate gave identical gradients.
5. Forward hooks verified actual example and batch counts for the selector, recent world model and memory adapter. A set of episode, clock and ordered pair keys independently counted distinct visits. The reported counts describe one forward pass per condition. The audit also repeated the loss call to check its gradient. The sparse counter named `updates` counts sampled estimator calls. In the production loop each call is followed by an optimizer step. The audit took zero such steps.

## Accounting and scope

Summing legal pair counts over all training clocks gives 60,455,316 possible forecasts for a reusable table and 138,393 active clocks per training epoch. Thirty epochs submit 16,607,160 requests with four paths and 66,428,640 with sixteen. For sixteen paths, duplicates must eliminate more than 8.99% of submitted requests to beat one reusable table by forecast count. Only a full run can measure the realized savings. Initialization costs, timing and model quality require separate comparisons.

One timing caveat emerged from reviewing [the evaluation wrapper](../../scripts/train_scorer/acquisition_sparse_run.py#L109-L127). The returned counts cover greedy scoring. The timer also covers a second selector pass checking the final pair via `A.streaming`, which processes all 96 rows through the maximum decision length, including padded clocks. This adds selector work and zero world model forecasts. Training counts are unaffected.

The audit is a CPU numerical check on three training rows. It establishes neither a forecast accuracy advantage nor successful long-horizon generalization. To reproduce with the original local training packages, run

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_audit.py
```
