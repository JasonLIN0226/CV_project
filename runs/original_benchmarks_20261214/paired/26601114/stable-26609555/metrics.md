# Mem-0 M1 on local stability-screened resets

The published schedule could not be reproduced. 5 published pickup reset(s) failed both native setup checks before action selection. Both policies repeated the complete pickup task using the first jointly stable replacements. The other four tasks retain their published seeds.

All rejected setups were [100058, 100065, 100080, 100083, 100088]. Accepted reserve seeds were [100102, 100103, 100104, 100105, 100106]. The fixed schedule bypasses local expert filtering. Expert checks are diagnostic only.

## Local paired execution

|Task|Pairs|FIFO %|Selector %|Wins / losses / ties|Change in pp [95% CI]|Expert successes FIFO / selector|Expert disagreements|
|---|---:|---:|---:|---:|---:|---:|---:|
|put_back_block|100|100.0|58.0|0 / 42 / 58|-42.00 [-52.04, -32.35]|100 / 100|0|
|rearrange_blocks|100|84.0|49.0|2 / 37 / 61|-35.00 [-45.26, -25.00]|100 / 100|0|
|swap_blocks|100|76.0|19.0|4 / 61 / 35|-57.00 [-68.00, -45.74]|98 / 100|2|
|swap_T|100|13.0|7.0|3 / 9 / 88|-6.00 [-12.75, +0.96]|96 / 94|2|
|observe_and_pickup|100|1.0|1.0|0 / 0 / 100|+0.00 [+0.00, +0.00]|99 / 98|1|
|all|500|54.8|26.8|9 / 149 / 342|-28.00 [-31.90, -24.17]|493 / 492|5|

Change is selector minus local FIFO. The 10,000 paired bootstrap draws group shared numeric seeds and weight tasks equally. Intervals condition on one fitted selector and this reset protocol. They exclude uncertainty over training and selection of setups.

Both arms matched on setup and pre-eviction action draws within tolerance. The audit records 0 trace warnings and 1 / 1 missing-grasp expert diagnostics (FIFO / selector). No expert verdict changes the denominator.

## Published seeds only

|Task|Observed / target|Release successes on overlap|Local FIFO / selector successes|Wins / losses / ties|Observed change in pp|Full-target bounds in pp|
|---|---:|---:|---:|---:|---:|---:|
|put_back_block|100 / 100|100|100 / 58|0 / 42 / 58|-42.00|[-42.00, -42.00]|
|rearrange_blocks|100 / 100|86|84 / 49|2 / 37 / 61|-35.00|[-35.00, -35.00]|
|swap_blocks|100 / 100|81|76 / 19|4 / 61 / 35|-57.00|[-57.00, -57.00]|
|swap_T|100 / 100|13|13 / 7|3 / 9 / 88|-6.00|[-6.00, -6.00]|
|observe_and_pickup|95 / 100|3|1 / 1|0 / 0 / 95|+0.00|[-5.00, +5.00]|
|all|495 / 500|283|274 / 134|9 / 149 / 337|-28.28|[-29.00, -27.00]|

The observed change pools only executed published pairs. To bound the five-task target, each unavailable pair contributes between −1 and +1 to the observed win margin before division by 500. Task bounds divide by 100. These are missing-data bounds, separate from sampling uncertainty. They assume shared-seed outcomes carry over despite the changed execution order. Reserve trials have no release outcomes. Unexecuted local trials remain blank.

Release counts refer to the retrained checkpoint’s published logs. This comparison measures executed success for a frozen robot policy. It cannot establish an advantage over other learned selectors or a causal improvement in world-model prediction.
