# Shuffling and interrupting plate contacts leaves little value for a second frame

**No condition qualified.** In the main precision condition, the 27-frame history added 16.67 points over recent observations. The causal two-frame reference recovered 86.81% of that gain. But the robot knows which probe it performs. Summarizing the three complete strokes with just 288 bytes gave 44.44% success, ahead of the causal reference at 39.47%. Even a privileged choice of zero, one or two RGB frames reached only 48.61%.

[Protocol](protocol.md) · [Original study and images](../README.md) · [Paired results](summary.json) · [Commands and paths](evidence.npz) · [Numerical audit](verification.json)

## Physical comparison

The original [LIBERO-Goal plate task](../protocol.md) and its separate precision objective use the same executed branches. The native criterion only requires reaching the target. The precision diagnostic additionally requires ending within 9 mm of a requested lateral coordinate, disclosed after writing memory. In both cases an action ends at first native success or on completing the commanded motion. On the native goal, recent and full history both achieved **75.00%** for all three conditions across frictions. The unmodified-friction controller result of 14/16 remains a separate single-task control.

The new experiment used 840 short calibration trials in LIBERO across 28 development setups and three friction values. Each trial registered physical contact and matched the corresponding long probe's command and gripper-position prefix. We randomized the order of complete and interrupted strokes at replay. Each stroke starts at the same restored setup, so ordering does not change its initial state. The final action table and four recent frames are unchanged. The 12 orders within each reset are repeated observations. All intervals resample the 16 development resets with orders, goals and friction variants grouped, conditioning on the 12 fit resets and fitted outcome model.

### Precision success by condition

| Rule | Three strokes shuffled | Five interruptions added | Ten interruptions added |
|---|---:|---:|---:|
| Recent only | 25.00% | 25.00% | 25.00% |
| Reactive choice after pressing | 23.61% | 23.61% | 23.61% |
| Full RGB / exact streaming equivalent | 44.44% | 42.36% | 41.67% |
| FIFO | 40.28% | 37.62% | 36.52% |
| Uniform reservoir, exact | 36.38% | 34.83% | 34.94% |
| First and last press | 26.04% | 25.87% | 26.16% |
| Fixed camera times | 42.53% | 41.49% | 40.39% |
| First and last camera samples | 40.62% | 37.44% | 36.23% |
| Two fixed complete probe types | 41.67% | 41.67% | 41.67% |
| **Stream over complete trials** | **44.44%** | **44.44%** | **44.44%** |
| Causal two-frame reference | 42.36% | 39.70% | 39.47% |
| Same greedy rule with advance goal | 41.67% | 39.12% | 38.14% |
| Privileged best single per request | 45.83% | 46.53% | 47.22% |
| Privileged best pair per request | 46.53% | 48.61% | 48.61% |
| Privileged best physically available action | 62.50% | 62.50% | 62.50% |

The twelve shuffled orders use the same trials at each difficulty. Nominal contact duration, pressure and sampling phase determine the incoming command code. The camera is the only observation of physical response. Every method can see the prescribed command code, public clock and any revealed goal. The servo separately uses proprioception to execute each candidate. No deployment rule receives a true contact flag, plate pose, friction or future trajectory.

### Why the ten-point test fails

| Main precision condition | Change in percentage points | Paired 95% interval |
|---|---:|---:|
| Full history over recent | +16.67 | +9.72 to +23.61 |
| Causal reference over complete-trial stream | −4.98 | −7.47 to −2.37 |
| Privileged best pair over best singleton | +1.39 | 0.00 to +3.47 |
| Privileged best of zero to two frames over complete-trial stream | +4.17 | +0.69 to +8.33 |

For each of 144 distinct physical request cases we exhaustively evaluated the frozen planner on the 351 possible frame pairs, 27 singletons and the empty memory. The bound lets the selector know the outcomes and requested goal. It also permits retrieval of discarded frames. Its maximum upper-bounds the success of any causal rule that returns up to two original frames and their prescribed command codes to this planner. A single best pair shared across goals attained the same aggregate ceiling. The bound applies only to these cases and this action decoder. The small gain from adding a second image indicates little complementarity under this decoder. It does not rule out better decoding, continuous action control or a different observation representation.

### Why a compact controller suffices

For each of 36 stored training trajectories, the frozen planner compares the observed image to the training image acquired at the same commanded phase. If the current observation is \(x_t\) and its code is \(c_t\), a streaming controller updates

\[
D_i\leftarrow D_i + \mathbf 1\{c_t\in S\}\,\lVert x_t - X_{i,c_t}\rVert_2^2,\qquad i=1,\ldots,36 .
\]

The controller adds the four recent distances and looks up the best action among the five closest trajectories, including all ties at the fifth distance. Taking all codes for \(S\) reproduced every full-history action exactly. Restricting \(S\) to the anchor and the original three complete press-and-slide trials ignores short strokes using only the known command schedule. Each variant needs 36 signed 64-bit running totals. The same static training bank is available to every policy. Its size scales with training examples and probe types. A pretrained world model need not admit this additive reduction.

The main condition has 390 calibration commands, 27 historical observations and 25 overflows. One two-frame policy uses 98,306 persistent bytes and one final planner lookup. The adaptive reference additionally makes four lookups per overflow, for 101 in total. Each stream makes one final lookup and compares 27 or seven incoming images with 36 templates, plus four recent observations. The reactive rule makes two lookups. Timing randomization leaves the stream invariant. The original frozen model already admits exact compact memory, so repeating this variation cannot establish a ten-point gain from the tested selector.

Under the [stopping rule](protocol.md), these failures end E4 for this configuration. Further recurrent and compressed alternatives could only increase the strongest competitor's success. No new GRU, learned selector, F2 or confirmation run was launched. This is an exploratory development screen on a modified task.

## Reproduction

Use the [original environment and artifacts](../reproduction.md) including the saved simulator anchors and camera archives. When staging a new run, copy the E4 scripts from this project and only this subdirectory's protocol before collection. Begin with a fresh E4 output and cache directory. Run the following from the project root with the same environment variables. The first two commands can run in parallel.

```bash
"$PY" -B scripts/evaluate/physical_libero_e4_collect.py --part 0
"$PY" -B scripts/evaluate/physical_libero_e4_even.py
"$PY" -B scripts/evaluate/physical_libero_e4.py
"$PY" -B scripts/evaluate/physical_libero_e4_verify.py
"$PY" -B tests/pusht/test_physical_libero_e4.py
```

The initial camera checks stopped when five of 49,152 channels differed by one intensity level. Initializing each renderer at the original first seed restored exact agreement. The even-seed worker uses that warm-up explicitly. Every accepted anchor and repeated press image passed exact pixel equality, including the 840 short trials. The [trial receipts](trials/) bind the local compressed camera arrays under `build/libero_physical/e4` to the original data. Accepted short trials used 22,680 additional simulator commands, with 182 seconds summed across the two workers. This count excludes worker startup, failed renderer checks and the prior experiment. The offline scoring pass took 3.39 seconds locally.

The [independent audit](../../../scripts/evaluate/physical_libero_e4_verify.py) reconstructed pixel distances, 97,536 pair-level action predictions across both goals and all conditions, and checked feasibility of 155,520 writes across causal and advance-goal replays. Six [unit tests](../../../tests/pusht/test_physical_libero_e4.py) cover timing, sibling matching, accumulator width, tie breaking, future independence and agreement with the earlier policy on synthetic inputs.
