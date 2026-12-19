# FetchSlide dispatch under a two-byte budget

**Training screen only. No candidate advanced.** The robot often needs history. Compact strategies can use it well. Of 13 initial candidates that appeared to pass all three point thresholds, none preserved a ten-point lead after adding stronger legal controls. The largest remaining lead among those 13 was 5.01 points. [Coverage check](coverage.json)

The [physical bank](../fetch_pairing_20261214/protocol.md) supplies recorded MuJoCo outcomes of each near and far puck combination. The robot selects a pair before one fixed push. Compatibility and arrival order are external constraints. Most variants allow any combination from the same lot of two near and two far items, for four lots and 16 actions. Each solo calibration is a 4-bit address and 4-bit cluster of log distance and impulse. The clock, public inspection schedule, static learned tables and current observation are common. No action feedback is available before committing. The goal is public unless a case explicitly samples a late request.

Training fixtures 71200–71279 fit the sensor quantizer, action-success table and compact codes. Fixtures 71280–71327 supply the exploratory pilot. All success rates use measured launches with contact and no workspace violation. The low-speed tasks require forward displacement in the stated window and speed at most the specified cap, estimated from the final 40 ms secant. Each arm uses the same sampled material assignments. The pilot resamples 128 permutations per fixture except for the preliminary shipment sweep with 32. Every fixture has the exact expected common-action value obtained by averaging all physical choices before random address assignment.

The causal reference retains two intact bytes. At each write it compares all three two-item successors by backward induction, integrating future sensor codes from training frequencies per role. The public schedule determines the upcoming addresses. The shared frozen outcome table marginalizes unavailable sensor codes. This is exact for an independent-arrival surrogate. Real items are assigned without replacement, and item selection itself can convey information. This is a feasible reference with no optimality claim. Compact variants store pending item codes and a rounded best action in a single 16-bit word. Each completed lot frees capacity for the incumbent. Some registers commit directly using the same training feedback. They test physical task qualification, separate from comparisons that require the same world model and decoder.

## What eliminated the apparent advantages

| Delivery condition | Recent % | Full % | Causal % | Competitor % | Competitor |
|---|---:|---:|---:|---:|---|
| Pipeline, 150 ± 40 mm in 3D | 31.12 | 76.16 | 68.46 | 76.42 | Two bits per pending item plus best action and score |
| Pipeline, late 140 or 160 ± 40 mm | 30.66 | 78.03 | 67.62 | 71.38 | Same register commits before request |
| Far first, 180 ± 50 mm, 0.06 m/s | 10.12 | 52.91 | 48.26 | 47.64 | Ternary codes and recycled capacity |
| Interleaved, same landing and speed | 10.12 | 52.91 | 48.18 | 47.33 | Mixed binary and ternary codes |
| Interleaved, 100 ± 30 mm, 0.08 m/s | 28.81 | 85.04 | 78.66 | 70.12 | Mixed binary and ternary codes |
| Two racks, 180 ± 50 mm, 0.12 m/s | 36.72 | 78.06 | 64.26 | 58.56 | One bit per pending item with recycled capacity |

The first row initially led a fixed one-bit-per-part map by 15.22 points. Keeping only pending partners and the current best frees enough capacity to reverse that comparison. The third row has a large observable-history gain of 42.79 points but only 0.62 points between the reference and the register, with a paired 95% interval of −2.36 to +3.56. Interleaving delays release of old items. Even its largest observed lead of 8.54 points (2.75 to 14.21) misses the ten-point threshold.

The two-rack variant instead tests 32 writes, one possible mate per part, and 16 actions. Each record uses a 5-bit address and a 3-bit sensor code. Two adjacent fixtures constitute one independent group. The common comparator above is an upper bound that knows the better rack before permutation. Uniform assignment gives 31.32%. The reference recovers 66.6% of full gain against the conservative comparator, and leads the register by 5.70 points (−1.73 to +13.12). The lead fails regardless of which comparator is used.

These intervals are descriptive percentile intervals from 20,000 resamples of 48 whole fixtures, or 24 rack pairs. They do not account for candidate or competitor selection. Several upper endpoints exceed ten points. This pilot supports stopping under the [roadmap](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) point thresholds and cannot establish equivalence. No new simulator launches, development evaluation, recurrent-model fitting, selector training or confirmation were performed. No method superiority follows.

## Artifacts and checks

- [Initial pilot](pilot.md) and [scores](pilot.json), [shortcut audit](stress.md) and [scores](stress.json), [coverage](coverage.md) and [scores](coverage.json).
- [Alternate-order correction](alternate.md) and [replacement scores](alternate.json). The original alternate-order registers in stress and coverage used an unfilled or stale slot when the first far part preceded the second near part. Use the replacement results for that order. The corrected register matched a direct calculation on all 12 cases and met or exceeded causal success in each. None of the 13 preliminary leaders used this order.
- [Two shipments](waves.md) and [scores](waves.json), [ternary register](register.md) and [scores](register.json), [interleaving and all requested speed cases](interleave.md) and [scores](interleave.json), [two racks](inventory.md) and [scores](inventory.json).
- [Verification](../../scripts/aggregate_results/fetch_dispatch2_verify.py) checks receipts, averages, address assignment, all legal terminal pair values, sampled backup entries and packed registers against direct computations. The register and adjacent result files report one-event lookahead in their lead calculation, with two-event results separately available. Including the latter can only lower those leads.

From the project root with Python 3.11.14, NumPy 1.26.4 and scikit-learn 1.9.1, verify the existing receipts using the last command. For full reproduction use a fresh output directory at this same relative path in a separate checkout, retaining the Markdown protocols and original bank and receipt. The scripts refuse to overwrite results.

```sh
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for suffix in "" _stress _waves _register _inventory _interleave _coverage _alternate; do
  python "scripts/aggregate_results/fetch_dispatch2${suffix}.py" || exit 1
done
python scripts/aggregate_results/fetch_dispatch2_verify.py
```
