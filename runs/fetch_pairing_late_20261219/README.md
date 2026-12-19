# Delayed orders on the two-puck FetchSlide handoff

**History matters, but a single step of lookahead gets close to the full planning reference.** On the primary 16-action task, full history improved timed delivery by 49.83 percentage points. Planning across all remaining inspections led one-event lookahead by only 1.51 points. The [E3 qualification criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) reject both inventory sizes. No new selector was fitted.

[Prewritten development plan](protocol.md) · [Full scores and paired intervals](results.json) · [Evaluator](../../scripts/aggregate_results/fetch_pairing_late.py) · [Independent update check](verify.py)

## Physical problem

The modified FetchSlide-v4 robot tests each near puck separately and then each far puck. The robot sees a four-bit reading derived from solo displacement and impulse, plus a four-bit address. Two bytes survive each inspection. Only after inspection does the controller learn which of two timed handoffs is required. It pairs a near puck with a far puck for one fixed stroke. The near puck must advance either 280 or 320 mm, and the far puck 170 mm, each within 30 mm axially at 1.04 seconds. The shared actuator cannot revise a pair after loading. Loading and reseating are external simulator operations.

The [archived catalog](../fetch_pairing_20261214/catalog.md) supplied a MuJoCo rollout for each available pair. Both goals were scored on one shared memory. These are replays of measured outcomes with a frozen task-specific success model and instrumented observations. No RGB model, pretrained general world model, new simulator trials or original benchmark scores are involved.

## Results

Success rates are percentages. The primary sample has four parts per role. The larger sample uses all eight per role. Both use the same 64 previously examined development fixtures and 128 paired inventories per fixture. Each order is equally likely. Reported intervals resample whole fixtures 20,000 times and condition on the original models.

| Information or controller | 16 actions | 64 actions |
|---|---:|---:|
| Common action without history, permutation expectation | 6.47 | 6.41 |
| Perfect choice with physical information | 65.95 | 98.77 |
| Frozen model with all readings | 56.30 | 89.59 |
| Two records, FIFO | 9.61 | 9.87 |
| Two records, reservoir | 12.76 | 12.23 |
| Best tested compact summary | 20.57 | 15.94 |
| Immediate estimated success | 35.08 | 51.53 |
| Partner coverage and 50% commitment threshold | 37.18 | 52.78 |
| One-event lookahead | 39.52 | 53.50 |
| Full planning reference with delayed order | 41.03 | 55.20 |
| Same planning reference given the order from the start | 47.46 | 75.24 |

| Qualification measure | 16 actions | 64 actions |
|---|---:|---:|
| Perfect information gain in points | +59.48 [58.26, 60.68] | +92.35 [92.11, 92.60] |
| History gain in points, require at least 15 | +49.83 [48.15, 51.42] | +83.18 [80.77, 85.31] |
| Recovery of history gain, require at least 70% | 69.36% | 58.65% |
| Lead over strongest assessed alternative in points, require at least 10 | +1.51 [1.04, 1.98] | +1.70 [0.52, 2.89] |

With a random address assignment, a fixed action succeeds at the inventory average. Whenever at least one but not all pairs work, every address loses under some permutations. The share of fixture, inventory and request cases with no universally optimal address was 65.95% and 98.77% respectively. These quantities concern the finite action menus.

## What changed when the goal arrived late?

Disclosing the goal before inspection improved reference success by 6.43 points [5.52, 7.32] and 20.04 points [18.07, 21.97]. A late order forces the same bank to support both actions. The reference maximizes predicted success separately for each order at the end, averages these values and then works backward through the inspections under the original manufacturing frequencies. It assumes independent arrivals, whereas the real inventory samples without replacement. It is feasible but does not establish an optimum. One-event lookahead uses the same final objective and predicts only the next inspection.

A [post hoc audit](verify.py) enumerated all retained pairs and granted a privileged selector knowledge of all future sensor values and both measured outcomes for every candidate. Even forcing it to save a common pair before learning which order arrives, this hypothetical selector achieved 58.56% and 89.94% with the same frozen action decoder. This is an upper bound on raw two-record policies with that decoder. The observed gap to the reference does not establish that the missing information is causally accessible.

The transfer check on the large inventory applies the previously trained single-order recurrent controllers without re-fitting. Each controller acts identically for both requests. These do not constitute a matched recurrent baseline for the new task. Neither inventory passes against even the one-event control, so further qualification and learned comparisons stop here. The small positive lookahead margins are exploratory, with no claim of superiority over learned memory policies.

## Reproduction

Use the existing local project environment with NumPy, the two archived catalog panels and their GRU receipts, and the original development bank. The evaluator refuses to overwrite the result. In a checkout with the saved result, run the verification command alone. It checks the input hashes, all one-event and full-horizon memory decisions, each retained pair's terminal value and each controller's paired fixture scores.

~~~sh
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/aggregate_results/fetch_pairing_late.py
python runs/fetch_pairing_late_20261219/verify.py
~~~
