# How long does the PushT selector keep the marker?

Post-fit development diagnostic of greedy deployment. The marker has three consecutive frames. The selector can store a frame at clock t when it leaves the four-frame recent window at t = frame + 4. Availability means at least one marked frame remains in either historical slot after the deletion. It does not measure whether the reader uses that evidence or how often sampled training paths survived.

## Availability by decisions since the last marker offer

Percent of all traces. The last column conditions on admission. Brackets give a 95% family bootstrap interval for the final unconditional rate.

| Data | Arm | +0 | +1 | +2 | +4 | +8 | +16 | +24 | +32 | Final | Final given admission |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v5b | cold4 | 97.9 | 97.6 | 97.2 | 97.2 | 96.5 | 95.1 | 93.1 | 93.1 | 92.0 [88.5, 95.1] | 94.0 |
| v5c | cold4 | 99.7 | 99.7 | 99.7 | 99.3 | 99.0 | 98.6 | 97.6 | 96.2 | 95.8 [93.1, 98.3] | 96.2 |

## Where the marker disappears

Each of the first three columns after the arm measures whether that specific frame entered memory when eligible. The next three columns partition the traces. A surviving marker at the final query is right-censored. The final column gives the percentage of all traces ending with two marked frames.

| Data | Arm | First | Middle | Last | Never admitted | Lost later | Survived | Both at final |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v5b | cold4 | 95.1 | 72.2 | 53.1 | 2.1 | 5.9 | 92.0 | 40.3 |
| v5c | cold4 | 96.9 | 90.3 | 66.3 | 0.3 | 3.8 | 95.8 | 68.1 |

## First irreversible absence

Counts out of 288 traces. Each trace contributes once. The last column contains traces still holding a marked frame at the final query.

| Data | Arm | Lag 0 | 1–4 | 5–8 | 9–16 | 17–32 | After 32 | Right-censored |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v5b | cold4 | 6 | 2 | 2 | 4 | 6 | 3 | 265 |
| v5c | cold4 | 1 | 1 | 1 | 1 | 7 | 1 | 276 |

Lag 0 is immediately after the third offer. During consecutive offers, replacing an earlier marked frame with another still leaves a marker. Once any frame enters, removing every marked frame by lag 0 would require two deletions on a single turn. Absence at lag 0 therefore means none entered. A later first absence is irreversible. The JSON gives first-absence and censoring counts at every lag, with denominators restricted to episodes reaching that lag.

Each row covers 32 development families, three siblings and three paired fits. Follow-up ranges from 34 to 47 decisions. All displayed lags include every trace. Intervals resample whole families 20,000 times with seed 65433 and condition on the trained policies. When no marker enters, conditional retention is undefined.

The post-fit check validates the full fit grid, query clocks, sibling timing, all original display endpoints, 66 earlier cue-hit rates and every irreversible slot transition. The four-path cold-start arm, when included, used CPU training. The main arms used H200. This is an exploratory analysis of already scored trajectories.
