# Two-byte controls on combined FetchSlide tasks

**The approximate causal pair policy falls short of the ten-point lead in all ten comparisons.** Extra calibration helped the compact recurrent controller. With 16 measurements, its 74.57% offset success was close to both causal references. The ten-point requirement applies to the strongest eligible alternative. A stronger identification control would reduce the reported gaps further.

[Design](compact_protocol.md) · [All estimates and runtime](compact_summary.json) · [Checks](compact_checks.json) · [Implementation](../../scripts/aggregate_results/physical_fetch_compact.py) · [Tests](../../tests/pusht/test_physical_fetch_compact.py)

## Late-goal success

All entries except the last column are success percentages. Fixed is the strongest previously archived simple rule, including recent-only. The final column gives causal minus the best of fixed, support, prototype, projected belief and GRU in percentage points with its paired 95% interval. Broader controls such as independent-cell identification are outside this table.

| Task | Trials | Full | Causal | Fixed | Support | Prototype | Belief | GRU | Lead [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 stations | 8 | 91.98 | 86.22 | 81.11 | 62.60 | 66.69 | 77.49 | 74.13 | +5.10 [+2.74, +7.33] |
| 4 stations | 8 | 91.81 | 82.71 | 77.71 | 52.78 | 56.32 | 62.45 | 59.17 | +5.00 [+2.22, +7.64] |
| 8 stations | 8 | 94.17 | 78.89 | 76.39 | 50.14 | 52.36 | 56.67 | 37.69 | +2.50 [-1.25, +6.25] |
| Double | 8 | 45.63 | 40.56 | 36.01 | 25.24 | 29.81 | 36.72 | 36.22 | +3.83 [+2.51, +5.17] |
| Offset, original | 8 | 85.10 | 70.42 | 65.21 | 52.92 | 51.09 | 62.53 | 57.38 | +5.21 [+2.15, +8.30] |
| Offset, conditional | 8 | 84.27 | 71.53 | 66.49 | 52.92 | 51.09 | 62.53 | 57.38 | +5.03 [+2.26, +7.99] |
| Offset, original | 12 | 89.20 | 71.70 | 64.38 | 51.74 | 52.51 | 63.84 | 65.10 | +6.60 [+4.83, +8.38] |
| Offset, conditional | 12 | 84.79 | 73.33 | 65.45 | 51.74 | 52.51 | 63.84 | 65.10 | +7.88 [+5.28, +10.66] |
| Offset, original | 16 | 89.90 | 73.72 | 69.48 | 51.53 | 53.14 | 64.81 | 74.57 | -0.86 [-3.54, +1.77] |
| Offset, conditional | 16 | 86.77 | 75.76 | 70.03 | 51.53 | 53.14 | 64.81 | 74.57 | +1.19 [-1.86, +4.04] |

The six offset rows use three shared sets of compact fits. Original and conditional refer to the two world models used by the full, pair and fixed controls. The GRU trained separately at each trial count. Its score rose from 57.38% at eight trials to 74.57% at sixteen. Both training and deployment saw more probes, so the increase cannot be attributed to deployment alone. The strongest lead, 7.88 points on the conditional twelve-trial offset test, has an interval extending above ten. Failure of the point criterion provides no evidence that every causal policy must fail. Even the closest privileged pair ceiling, double delivery, was 10.22 points above the best simple control in this table.

## Physical and memory limits

These are modified, independently executed MuJoCo FetchSlide trials composed into orders. Each byte entering a writer identifies one elementary launch and its binned travel. Each filter retains one unsigned 16-bit index. The GRU keeps two quantized hidden values. There is no other history, early goal access or stored clock. Training outcomes teach the action predictions. The writer never receives private friction, simulator state or development outcomes. The imported support, prototype and belief rules map a shared index to a table of 16 actions by five goals. These methods have their own prediction models, making this a system comparison. No selector was trained.

Two bytes is a persistent per-episode cap. Shared arrays require additional storage. The projected belief models used 28.6–114.6 MB, compared with 47,776 bytes for GRU parameters. Support reached its 65,536-state cap on the two-station, double and offset panels. Shared array counts exclude Python data structures and temporary computation. All four methods made one final action table per input profile. See the JSON for per-fit runtimes, dictionary sizes and state counts.

## Reproduction

The 96 training and 48 development fixtures are disjoint. There are 24, 12 and 6 independent development groups at two, four and eight stations. Double and offset use the two-station groups. We averaged success over three fitted seeds, retaining all 24 joint profiles, five goals and fits within a group for 20,000 paired resamples. Intervals are conditional on the observed best simple control and fitted models. Reused development data and multiple comparisons preclude a confirmation claim.

The Mac ran 61 new controller fits and checked nine archived station GRUs. The [independent replay](compact_checks.json) reproduced 165,600 selected action outcomes across fits and 735 intervals. No additional simulation was performed. Run the Python module from the repository root with PYTHONPATH=src:. and OMP_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1. The phases are `filters` (NumPy and scikit-learn), `belief` (NumPy), `gru` (PyTorch), and `report` (NumPy). Output filenames start with `compact_` and include the phase and panel. The [archived station GRUs](stations_gru.json) remain separate. Existing fit receipts are checked before reuse.
