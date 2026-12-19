# Two-slot transfer from the full-history PushT reader

[Development design](protocol.md) · [Machine-readable settings](settings.json) · [Training and evaluation](../../scripts/train_scorer/acquisition_pusht_transfer.py) · [Paired reporting](../../scripts/aggregate_results/acquisition_pusht_transfer.py) · [Launcher](../../torch/acquisition_pusht_transfer.sbatch)

This follow-up asks whether the policy can learn to retain evidence that a frozen dense-trained reader can decode when it receives exactly two slots. The primary comparison changes only the selector on the same reader. The reference uses the original A4 policy's exact deployed indices, including at the earlier query. The refit starts from the original initial random seed and computes new terminal costs with A6.

| Torch job | Purpose | Status when staged on 12 December |
|---|---|---|
| 26373379 | CPU preflight | Passed all five unit checks and verified frozen pair costs for all six reader fits |
| 26373401 | First GPU array | All six stopped during optimizer initialization. The file check misclassified PyTorch's ONNX diagnostics module as a project diagnostic. No selector updates occurred. |
| 26373402 | First report | Cancelled by dependency |
| 26374548 | Corrected preflight | All nine tests and all six readout checks passed with file restrictions active during optimizer initialization |
| 26374579 | Replacement GPU array | All six fits completed |
| 26374580 | First report | Failed writing a NumPy Boolean to JSON after all fits had completed |
| 26375517 | Corrected report | [Paired results](results.md) and [complete estimates](summary.json) generated from the same six fits after converting the flag to a Python Boolean |

Tasks 0–5 alternate v5b and v5c for reader–selector seeds (17, 113), (29, 127) and (43, 149). The launcher accepts `check`, `fit` and `report`. The second argument to `fit` can specify a separate checkpoint directory. The original partial tables remain under `reproduction/acquisition_transfer_20261212`. The replacement writes to `reproduction/acquisition_transfer_20261212_retry1` in the configured Torch scratch root. Both use the same source checkpoints and training settings. The file check allows only installed PyTorch Python modules through the diagnostic-name exception. Project diagnostics, validation and privileged artifacts remain excluded from fitting.

Each successful fit saves a `transfer_<reader seed>.json` in the corresponding variant directory here. Scores are development evidence only. No markers, diagnostic results, evaluation split or physical simulator are accessed in this follow-up.
