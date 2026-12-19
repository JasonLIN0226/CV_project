# Two-byte controls narrow the gap on FetchSlide with an asymmetric load

**E3 still fails.** The measured lead of the causal pair fell from 6.96 to 2.05 percentage points. A simple two-regime summary retained most of the relevant information. Keeping the original frozen predictor and ranking individual records by calibrated success reduced the lead to 3.75 points.

| Bounded control | Success | Causal pair minus control, pp [95%] |
|---|---:|---:|
| Earlier best, two central commands | 56.00% | +6.96 [5.02, 8.87] |
| Predicted individual gain | 52.45% | +10.51 [8.53, 12.50] |
| Calibrated individual gain | 54.04% | +8.92 [6.98, 10.88] |
| Calibrated individual success | 59.21% | +3.75 [2.21, 5.28] |
| Coverage of calibrated gains | 58.01% | +4.95 [3.16, 6.64] |
| One axial sum and drift count | 51.25% | +11.71 [9.54, 13.89] |
| Two axial sums and drift count | 60.91% | +2.05 [0.46, 3.72] |

The causal pair scored 62.96% and full history scored 64.14%. The first five controls retain two probes for the identical frozen forecast. They need no extra episode state. Each new ranking uses a 30,720-byte shared utility table. The last two use their own training-derived decoder, making them compact system controls. All methods saw the original eight probe tokens and the same 15 late goals.

## Why the summary matters

The [training-only selection](summary_train.json) split launch IDs at 10. Summing displacement octiles separately below and above this speed preserves differences in how the track responds to shorter and longer launches. Pooling both groups into a single sum scored 9.66 points lower. The stronger estimator also stores the lower-speed count and total positive lateral signs. These four integers fit in 41,661 distinct states, including all intermediate addresses.

The estimator's improvement does not prove that it recovered the hidden friction or mass. Its shared kernel decoder uses 39,788,000 bytes of fixed tables including the fallback. Nine of 432 profiles had an unmatched split count and received the scalar estimate. Of all profile-goal decisions, the causal pair succeeded where the summary failed in 8.56% and failed where the summary succeeded in 6.51%. Neither dominated every case.

## Evidence and limits

The [protocol](summary.md) followed the [original development result](load_controls.json). All new estimates used only the 96 training families. Training took 1.84 seconds and development scoring took 0.39 seconds locally. The [paired results and decisions](summary_controls.json) reuse 48 development families. Each family keeps all nine siblings and 15 goals together in 20,000 bootstrap draws. Intervals describe these comparisons after prior exposure and choice among controls. No confirmation cases were examined.

The [independent checks](../../scripts/aggregate_results/physical_fetch_summary_checks.py) reproduced the training estimates, enumerated all 41,661 codes, and verified 38,880 action scores and 44 intervals.
