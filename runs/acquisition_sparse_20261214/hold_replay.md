# PushT · replay of longer rendezvous holds

**The final prediction problem is pixel-exact. Four new history images need encoding.** The [replay](../../scripts/prepare_data/acquisition_sparse_hold.py) matched the [archived hashes](native_hashes.json) for all 192 original RGB sequences and float32 actions. Both renderings used the same 32 development families and all three siblings. Query clocks, normalized actions through +12 and family order matched the local validation tensors. No training or confirmation trajectory was opened.

After frame 42 the simulator continued the same position command for 64 or 192 extra control steps. There was no state reset. The v5c distractor clock stayed at 42 during the extension and resumed at 43. Marker timing stayed fixed. The original query at frames 50–56 moved to 114–120 or 242–248. All 384 extended rollouts reproduced the final four recent frames and every subsequent frame, including +6 and +12, exactly. The action suffix and contact counts also matched. The [protocol](hold_plan.md) tests longer retention with repeated content.

| New image per rendering | Family | +64 frame indices | +192 frame indices |
|---|---|---|---|
| First, settling at the hold | 018 | 44–106 | 44–234 |
| Second, early in the gap | 027 | 108 | 236 |

Indices are zero-based and inclusive. All three siblings use the same mapping. In the [receipt](hold_replay.json), `versions[v].delays[d]` gives `frame_map`, `action_map` and `query` for each of the 96 ordered IDs. A nonnegative entry addresses the original episode. A negative frame code c addresses row −1−c of `build/acquisition_sparse_20261214/hold_new_{v}.npy`. Each file contains two uint8 RGB images at 96 × 96. Together the maps and new images reconstruct every simulated frame exactly. For the frozen predictor, use inputs through the shifted query, actions through the +12 horizon and the original targets. The new images require the original frozen encoder and projection before scoring.

The physical state has small residual differences. From the recent window onward, maximum absolute coordinate changes were 0.000467 for the pusher and 0.00000103 for block keypoints in the 512-unit arena. Matching used strict array equality for pixels, actions and contact counts. No approximate image substitution was used.

## Reproduce locally

Use the pinned simulator environment with PyTorch available from its parent environment. The script uses two local workers and verifies existing outputs without replacing them.

```sh
PYTHONPATH=src:. /private/tmp/pusht-sparse-hold-env/bin/python -B scripts/prepare_data/acquisition_sparse_hold.py
```
