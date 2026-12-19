# L2M-style supervision target ablation

[Protocol and identity](protocol.md) · [Schedule](settings.json) · [Training and scoring](../../scripts/train_scorer/acquisition_pusht_imitation.py) · [Aggregation](../../scripts/aggregate_results/acquisition_pusht_imitation.py) · [Launcher](../../torch/acquisition_pusht_imitation.sbatch)

The deployment system uses the existing two-slot A6 reader and selector architecture. The intervention changes the training target to full-history forecasts. The primary effect uses observed-trained minus imitation-trained MSE against observed futures. A separate descriptive analysis verifies the decomposition into the full-reference distance difference and the residual cross term.

| Torch job | Status when staged |
|---|---|
| 26373601 | Discarded initial CPU allocation. Synchronization was incomplete and the empty log recorded no checks. |
| 26373739 | Successful preflight after both scripts synchronized. Five unit tests passed. The largest discrepancy in 120 direct pair checks across six fits was 6.56 × 10⁻⁷. |
| 26373772, 26373773 | Cancelled by dependency after the initial transfer array failed during optimizer initialization |
| 26374549 | Repeated preflight passed after correcting the file check for installed PyTorch modules |
| 26374581 | All six GPU fits completed after 26374549 and replacement transfer array 26374579 |
| 26374583 | Cancelled by dependency when transfer report 26374580 failed at JSON export |
| 26375518 | [Primary report](results.md) completed after 26374581 and corrected transfer report 26375517 |
| 26376064 | [Hardware sensitivity](../acquisition_imitation_20261212_matched/protocol.md), clean reader 17 completed on H200 |
| 26376216 | Stopped because the last fit also needed a hardware repeat, distractor reader 43 |
| 26408780 | Repeat distractor reader 43 on RTX PRO 6000 |
| 26408781 | Hardware sensitivity report after the second repeat |

The GPU scheduling options and environment selection match the paired transfer. Hardware and PyTorch versions are checked and reported for each fit. Individual results appear in each variant's `imitation_<reader seed>.json` and the report job generates `results.md` and `summary.json`. The configured Torch scratch directory stores the full reference coefficients, two-slot costs, selector and fit metadata under `reproduction/acquisition_imitation_20261212`. This study is development-only.
