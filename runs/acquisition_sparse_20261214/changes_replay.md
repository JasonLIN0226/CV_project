# PushT v5c · distractor interference during a physical hold

**The only change between paired extended trials is visual.** The [replay](../../scripts/prepare_data/acquisition_sparse_changes.py) uses all 32 development families and three siblings per family in the [plan](changes_plan.md). Original RGB and float32 absolute actions matched all 96 [archived hashes](native_hashes.json). Query clocks and normalized actions through +12 matched the validation tensors.

After frame 42, the simulator advanced 64 or 192 extra steps with the same position command. The v5c generator drew one or two new dots at each added step using the family seed and clock 10000 + j, starting at j = 0. Clock 43 resumed after the hold. Siblings shared the same distractors. The +64 prefix matched the first 64 extra frames of +192 exactly.

At each delay the [static control](hold_replay.md) ran independently. Every command, recorded pose, keypoint, pusher position, contact count and collision impulse matched. All RGB outside the hold matched between conditions. The last four observations and every subsequent frame, including +6 and +12 targets, also matched the original short episodes. Their continuous states can differ slightly from extended runs.

| Added steps | Changed frames across siblings | Distinct new hold images | Compared impulse events |
|---|---:|---:|---:|
| 64 | 6,144 / 6,144 | 2,047 | 14,487 |
| 192 | 18,432 / 18,432 | 6,142 | 14,487 |

Independent draws can repeat. In family 001 the draw at j = 26 reproduced native frame 41. In family 020 the draws at j = 107 and 191 yielded identical pixels.

The [receipt](changes_replay.json) maps frames to original episode indices or negative codes c. For c < 0, use row −1−c of `build/acquisition_sparse_20261214/changes_new_v5c.npy`. The 6,143 distinct 96 × 96 uint8 RGB images include the early gap image in family 027. SHA-256 hashes and exact array comparisons verified the mapping. This replay used no training or confirmation trajectories.

```sh
PYTHONPATH=src:. /private/tmp/pusht-sparse-hold-env/bin/python -B scripts/prepare_data/acquisition_sparse_changes.py
```
