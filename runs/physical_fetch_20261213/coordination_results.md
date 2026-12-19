# Coordinating two FetchSlide releases

**Knowing the goal earlier helped both the causal writer and a simple rule.** The late order demands a single pair of observations useful across five possible landing offsets. When the order is known, selecting two fixtures whose predicted travel difference matches the target often suffices. These are combinations of separately executed MuJoCo launches. The pucks do not interact.

## One assigned pair of fixtures

See [the first screen](tandem.md), [conditional forecast](offset_followup.md) and [compact controls](compact.md). At 12 calibration records, the conditional model appeared promising. It reached 73.33% and led the original panel by 7.88 points. A stronger two-byte control projects a separate response distribution into one byte per fixture. It reached 72.51%, reducing that lead to 0.82 points. A two-byte limit counts persistent episode state. A bank of shared population hypotheses and the calculations for updating it have separate costs.

[Sensor and precision tests](resolution.md) varied the number of calibrations (8, 12, 16), travel bins (absolute, speed-conditioned) and tolerated miss (25 or 50 mm). The largest observed lead of this reference in those 12 checks was 3.02 points. A more precise instrument sometimes raised full-history success without improving the two retained records. For example, at 16 trials and 50 mm, speed-conditioned bins raised full-history success from 86.77% to 92.95% while the causal pair fell from 75.76% to 73.40%. Keeping the same two bytes across the two situations limits the information passed to the planner.

## Choose one of four fixtures on each side

Here one calibration shot is available per fixture. Success uses both real releases and requires the requested signed difference in axial travel. The original 50 mm tolerance and a separate 25 mm precision test appear below. All numbers are percentages. Each row reports the stronger of the two feasible pair references and the strongest measured deployable alternative separately by goal timing. These selected point estimates are development diagnostics. All 10 rows share six independent octets of setups.

| Probe → release | Tolerance | Recent | Full | Late pair | Late control | Early pair | Early control |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 → 11 | 50 | 26.0 | 72.6 | 51.5 | 56.9 | 68.3 | 66.0 |
| 8 → 11 | 25 | 12.2 | 43.9 | 27.4 | 31.1 | 38.3 | 34.9 |
| 8 → 8 | 50 | 24.4 | 94.6 | 63.3 | 66.8 | 87.1 | 85.7 |
| 8 → 8 | 25 | 12.8 | 77.4 | 36.2 | 36.8 | 62.2 | 62.5 |
| 4 or 10 → 11 | 50 | 26.0 | 53.6 | 43.9 | 45.8 | 51.1 | 49.7 |
| 4 or 10 → 11 | 25 | 12.2 | 28.8 | 24.6 | 23.5 | 27.5 | 26.7 |
| 4 → 11 | 50 | 26.0 | 43.3 | 39.2 | 39.3 | 42.9 | 43.2 |
| 4 → 11 | 25 | 12.2 | 23.8 | 19.9 | 20.3 | 21.8 | 24.0 |
| 10 → 11 | 50 | 26.0 | 59.6 | 43.6 | 50.1 | 57.6 | 56.7 |
| 10 → 11 | 25 | 12.2 | 33.9 | 26.0 | 27.8 | 29.0 | 28.3 |

The [constant-probe](dispatch.md) and [mixed-probe](variable.md) cases differ in sensor encoding. Compare the last six rows with one another to isolate probe informativeness. Only the early writer can use the final request at calibration. The late writer projects from the three observations in hand or compares estimated pair returns, without a claim of optimality. Simple alternatives include a two-bit estimate per station and matching measured or predicted distances. For the mixed probes a further rule minimizes expected squared offset error using conditional means and variances. The development lead stays below ten points before imposing the remaining controls.

[Recheck and paired intervals](recheck.json) · [Verification script](../../scripts/aggregate_results/physical_fetch_recheck.py). We recomputed 1,235,520 action outcomes from stored decisions across these 22 screens. This counts each policy and target, with reused calibration records. The recheck also recovered the 10 dispatch screens' decisions from their stored memories. Initial machine outputs include a family-specific best common action as a conservative bound for recent control. That figure uses outcomes. This table and the recheck exclude it when ranking deployable controls. The highest observed late lead in those 10 screens remains only 1.1 points. None of these designs proceeds to F2.
