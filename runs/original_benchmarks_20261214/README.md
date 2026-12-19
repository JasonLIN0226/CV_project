# Testing memory retention on the original benchmarks

**Replacing FIFO with our sampled-risk selector reduced success from 54.8% to 26.8% on frozen Mem-0.** The paired change was −28.0 percentage points across five RMBench M(1) tasks. This tests whether the learned eviction rule transfers to a pretrained robot policy. The [previous SPACE experiment](../space_pusht_20261212/README.md) adapted that controller to PushT. Its original Assembly101 evaluation remains separate.

## RMBench

### Executed success on 500 local pairs

Each row compares the same 100 resets in both arms. The change is learned eviction minus native FIFO. A win means only the selector succeeded. A loss means only FIFO succeeded.

| Task | Mem-0 + FIFO | Mem-0 + learned eviction | Change in pp [95% interval] | Wins / losses / ties |
|---|---:|---:|---:|---:|
| Put Back Block | 100% | 58% | −42 [−52.0, −32.4] | 0 / 42 / 58 |
| Rearrange Blocks | 84% | 49% | −35 [−45.3, −25.0] | 2 / 37 / 61 |
| Swap Blocks | 76% | 19% | −57 [−68.0, −45.7] | 4 / 61 / 35 |
| Swap T | 13% | 7% | −6 [−12.7, +1.0] | 3 / 9 / 88 |
| Observe and Pick Up | 1% | 1% | 0 [0, 0] | 0 / 0 / 100 |
| **Equal-task mean** | **54.8% (274/500)** | **26.8% (134/500)** | **−28.0 [−31.9, −24.2]** | **9 / 149 / 342** |

The three block tasks account for 134 of the 140 net lost successes. Swap T's interval includes zero. Both arms succeeded only on pickup seed 100019. Resampling identical paired outcomes produces a zero-width interval for pickup and cannot establish equivalence.

**What changed in memory.** Across 268,430 overflow decisions the selector rejected 161,769 arrivals (60.3%) and dropped the oldest entry only 4,046 times (1.5%). Native FIFO always accepts the arrival. A model trained on consecutive frames may interpret window rank as elapsed time. Keeping older entries changes that relationship. The [demonstration diagnostic](#frozen-selector-and-development-diagnostic) already found about five times the FIFO action error before deployment. Neither observation isolates the cause of the success drop. The counts pool all writes, including writes after the final useful action query, and longer episodes contribute more writes.

**Pairing checks.** The [audit](paired/26601114/stable-26609555/stable_audit.json) verified the same checkpoint, input and normalization files, setup, precision and pre-eviction random draws across arms. All 1,000 paired action chunks at observations 0 and 30 matched exactly. The first possible effect on actions is at observation 60. Both arms ran on NVIDIA L40S with PyTorch 2.6.0+cu124 without triggering the precision fallback. The action horizon, update timing and simulator step limits were identical. Episodes end on success, so the realized counts of action queries differed (7,858 FIFO and 9,431 selector).

**Release overlap.** Five published pickup resets failed both setup scans before any policy acted. Both arms used the same five stable replacements and failed all five. On the [495 executable published pairs](paired/26601114/stable-26609555/published_overlap.csv), FIFO succeeded 274 times and learned eviction 134 times, a pooled change of −28.28 points. Holding those outcomes fixed, assigning every unavailable pair in either direction bounds the original 500-pair change at **−29 to −27 points**. These are missing-data bounds. The intervals in the table instead quantify reset variation for one trained selector. Local expert checks disagreed on five resets and had no effect on admission.

The released model's logs contain 283 successes on those 495 shared pairs. Fresh FIFO gained 19 and lost 28 relative to the released outcomes. We use fresh FIFO as the control so that this difference in reproduction cannot be attributed to eviction.

[Audit report](paired/26601114/stable-26609555/metrics.md) · [Paired outcomes](paired/26601114/stable-26609555/matched_trials.csv) · [Task statistics](paired/26601114/stable-26609555/local_pairs.csv) · [Training and reset protocol](selector_protocol.md)

### What the comparison tests

**Frozen-policy transfer.** Both arms use the same Mem-0 robot policy. The [released implementation](https://github.com/RoboTwin-Platform/RMBench/blob/fbd96fc57adef6d2915034fdefbc3f85899873c2/policy/Mem-0/source/models/execution_module/memory_bank/memory_bank.py#L677-L710) learns how to read the sliding window and the protected anchor through cross-attention. The [window update](https://github.com/RoboTwin-Platform/RMBench/blob/fbd96fc57adef6d2915034fdefbc3f85899873c2/policy/Mem-0/source/models/execution_module/memory_bank/memory_bank.py#L414-L442) always removes the oldest entry on overflow. We replace that decision alone.

| Arm | How Mem-0 reads history | Which item leaves a full window |
|---|---|---|
| Native Mem-0 + FIFO | Frozen learned cross-attention | Oldest entry |
| Mem-0 + sampled-risk selector | Same frozen cross-attention | Learned policy chooses among 30 stored entries and the arrival |

The paired success difference measures the effect of changing eviction in a policy trained with FIFO. Under the [roadmap's comparison rules](../../docs/context-retention-for-pretrained-world-models.md#fair-comparisons), FIFO is a diagnostic control. **This comparison includes zero competing learned eviction policies.** A claim about relative selector quality requires a second trained retention policy with matched deployment resources. The frozen action policy predicts robot commands, so the test also leaves world-model forecasting, the physical mechanism and joint adaptation open.

### Published reference numbers

The [RMBench authors](https://github.com/RoboTwin-Platform/RMBench#-updates) could not recover the original Mem-0 checkpoints. The [paper](https://arxiv.org/html/2603.01229v4#A4) used separate models. The [replacement release](https://huggingface.co/qiuly/Mem-0-m1mix-RMBench) trained one model jointly on the five single-dependency tasks. The 3.8 percentage point difference below precedes any change to the retention rule.

| M(1) success | [Paper, Table I](https://arxiv.org/pdf/2603.01229v4#page=6) | [Retrained model, released logs](m1_audit.json) |
|---|---:|---:|
| Put Back Block | 90% | 100/100 |
| Rearrange Blocks | 89% | 86/100 |
| Swap Blocks | 67% | 81/100 |
| Swap T | 14% | 13/100 |
| Observe and Pick Up | 4% | 3/100 |
| **Mean** | **52.8%** | **56.6%** |

These are external results. We recounted the authors’ 500 episodes and checked each task against its declared success rate. The [seed manifest](m1_seeds.csv) includes gaps from expert feasibility filtering. The released outcomes were excluded from training and model selection. The primary comparison uses a **fresh native FIFO run** paired by task and seed. Both arms must match the frozen local schedule exactly. The [reset contingency](selector_protocol.md#reset-failure-contingency-december-14) accounts for five published pickup scenes that failed to initialize.

The 500 task–seed pairs share 154 numeric reset seeds. The descriptive 95% intervals resample those seeds 10,000 times, preserve all tasks using a seed, and average the five paired task differences equally. They describe sensitivity to the available resets. They omit training variation, and zero discordant pairs can give a degenerate interval. Use separate development and confirmation evidence for method claims.

[Five closer world-action models](robot_methods.md) lack verified, runnable RMBench memory checkpoints in our review.

**What stays fixed.** Use the released execution weights and normalization, original head-camera observations, robot state, verbatim instructions, 30-action horizon, and 100 accepted episodes on each `demo_clean` task. M(1) uses no planning calls. The protected initial anchor, 30 window entries, chronological positions, action head, trained attention, update timing, success criteria and simulator remain fixed. [CPU integration tests](mem0_hook.md) checked the eviction hook on synthetic vectors. The first overflow can only alter a subsequent model read. Task success depends on control and perception as well as retention. Low performance alone does not identify a memory bottleneck.

The [source revision](https://github.com/RoboTwin-Platform/RMBench/tree/fbd96fc57adef6d2915034fdefbc3f85899873c2) is the last public commit before the June evaluation logs. The release does not specify the authors’ exact working tree. This revision retains their original `script/eval_policy.py` entry point. The [launcher](../../scripts/evaluate/native_rmbench_fifo.py) checks 13 source files and the released text artifacts. Execution additionally verifies the assembled checkpoint. The isolated working directory keeps each task's temporary video files separate. The official CLI parser accepted all five launch configurations locally.

### Reproduction

Run from the project root. The [audit](../../scripts/aggregate_results/native_rmbench.py) downloads only small public text files. [Model and simulator staging](../../scripts/evaluate/native_rmbench_assets.py) uses separate scratch storage.

```bash
mkdir -p build/native_bench
curl -fLsS https://codeload.github.com/RoboTwin-Platform/RMBench/tar.gz/fbd96fc57adef6d2915034fdefbc3f85899873c2 \
    -o build/native_bench/rmbench.tar.gz
python -m scripts.aggregate_results.native_rmbench --download --out build/native_bench/audit
```

The CPU preparation job verifies and unpacks the archive on Torch into `$work/RMBench`, where `work=$BM_SCRATCH/reproduction/rmbench_m1_20261214`. For an installed copy run the following preflight inside a compute allocation.

```bash
python -m scripts.evaluate.native_rmbench_fifo --root "$work/RMBench" \
    --checkpoint "$work/m1_mix_final_step50000.pt" --task swap_blocks
```

The [Slurm driver](../../torch/native_rmbench.sbatch) separates source staging, asset download, CPU compilation, [GPU and rendering checks](../../torch/native_rmbench_env.sh), and native evaluation. The installer requests FlashAttention 2.7.4.post1 for PyTorch 2.6 wheel compatibility in place of the authors’ 2.6.1. It pins PyTorch3D to V0.7.8 and retains cuRobo v0.7.8.

To regenerate the paired report from the completed run, use the [stability-aware audit](../../scripts/aggregate_results/native_rmbench_stable.py) in a compute allocation with the released text files in `build/native_bench/released`. It checks all ten deployment records, the fitted selector, the two independent setup scans and the action traces. Use a fresh output directory. The audit automatically resolves the nested pickup records for the specified manifest.

```bash
run=runs/original_benchmarks_20261214
python -B -m scripts.aggregate_results.native_rmbench_stable \
    --rerun "$run/fifo/26601111" --candidate "$run/selector/26601114" \
    --manifest "$run/stability/26609555/manifest.json" \
    --out build/native_bench/recheck-26601114
```

### Torch submissions on December 14

| Job | Function |
|---|---|
| 26590064 | Verified the archive, 13 critical files and official text release. The separate Assembly101 check returned HTTP 403. |
| 26590132 | [Verified](rm1-assets-26590132_4294967294.log) the official Mem-0, Qwen and simulator assets. The assembled checkpoint contains 15,299,555,352 bytes and matched the authors’ SHA-256. |
| 26590389 | Verified CUDA compilation with isolated GCC 12 after the default GCC 14 failed. |
| 26590478 | CPU build completed. The earlier 26590240 exited without the final compile receipt. |
| 26590956 | [Replayed trained memory and classifier weights](trained_bank_26590956.json) on synthetic vectors. The FIFO hook matched the FP32 control. A BF16 input triggered a dtype mismatch on CPU. |
| 26591040 | [Isolated the mismatch](trained_bank_26591040.json). Feeding FP32 inputs to the classifier restored exact FIFO parity for 61 updates with a BF16 bank. GPU deployment records native head precision and only retries an actual mixed-dtype error, restoring the draw before retrying. |
| 26590137, 26590592–94 | Retired the pending original FIFO chain when the faster GPU path passed verification. |
| 26598203 | [Decoded all 250 demonstrations](rm1-demos-26598203_4294967294.log) with no exact duplicates on the three recorded hashes. |
| 26598191, 26598344, 26598497 | Installed private graphics libraries and Rich, then staged and checked 172 extra release assets. The follow-up CPU import 26598498 reached cuRobo's CUDA initialization, which requires a GPU. |
| 26598346 | The first encoding attempt stopped at NumPy 1.26's multiarray import. Dependent fit 26598347, selector 26598361 and comparison 26598362 were invalidated. No scores. |
| 26598646, 26598647 | Encoded the 250 demonstrations and fit the [sampled-risk selector](selector_protocol.md). |
| 26598648 | [Passed](rm1-render-26598648_4294967294.log) task imports, CUDA operations and the original SAPIEN render check on an L40S. |
| 26598968, 26598970–72 | Native filter pilot. The first Swap Blocks seed matched. At the second episode the local expert accepted 100002 and the paper release listed 100008. The ordered-seed guard stopped the task. Retired the entire pilot chain. Its outcomes have no role in the paired estimate. |
| 26601111, 26601114 | Native and learned arrays on the same published reset schedule. The first four tasks run under the original fixed-seed launcher. Both Observe and Pick Up attempts stopped before policy execution at seed 100018 when the local expert found no grasp pose. No partial episodes are carried into its replacement. |
| 26605731, 26605732 | Repeat all 100 Observe and Pick Up resets in each arm. The [pickup launcher](../../scripts/evaluate/native_rmbench_pickup.py) records the pinned expert's missing-grasp assertion as an infeasible diagnostic. It preserves fresh policy setup and the native success test. Other exceptions still stop the job. |
| 26605735, 26605736 | Audit jobs for the original reset list. Superseded when the local simulator rejected a scene at initialization. |
| 26608767 | Unchanged retry also failed the native stability check on seed 100058 before the policy acted. |
| 26609555 | Two [setup scans](stability/26609555/manifest.json) agreed on every candidate. Rejected 100058, 100065, 100080, 100083 and 100088. The next five stable seeds were 100102–100106. |
| 26609949, 26609951 | Full reruns of Observe and Pick Up on the same 100 stable setups, preserving the other four task schedules. |
| 26610266, 26610745 | Earlier audit dependencies superseded after Swap T interruptions. |
| 26610743, 26613221 | Resumed Swap T from the saved native and selector episode prefixes in series 26601111 and 26601114. |
| 26613222 | [Passed the paired audit](rm1-stable-audit-26613222_4294967294.log) for the local 500 pairs and a separate analysis of the 495 available published pairs. |

This is the submission record. A scheduler ID alone establishes no result. The GPU installer shares the CPU build's scratch environment and uses an exclusive installation lock. Each task publishes its complete log only after the deployment checks and seed comparison pass.

**Reset protocol.** The pilot established that fresh filtering changes the population. Both arms replay the published seeds in order, except for five pickup resets where the local simulator failed to initialize. The [predeclared fallback](selector_protocol.md#reset-failure-contingency-december-14) uses the first stable replacements agreed on by two independent setup scans. The local expert attempts each scheduled seed, and its feasibility decision is diagnostic. It cannot replace a seed or change the denominator. Setup errors stop the run. The native action and success loop is preserved. The comparison does not replicate the authors’ expert filtering process or establish that their simulator would render identical frames.

For a fresh rerun on Torch from the synchronized checkout, `bash torch/submit_native_rmbench.sh 26598648 26598647 26609555` uses the verified GPU environment, frozen selector and frozen reset manifest. All three numbers identify existing scratch artifacts. The local [manifest checksum](stability/26609555/manifest.sha256) and [selector checksum](train/26598647/selector.sha256) identify the data used in this run.

[Submission](../../torch/submit_native_rmbench.sh) uses preemptible L40S capacity. Each launch writes to a distinct attempt directory. After an episode [the restart helper](../../scripts/evaluate/native_rmbench_resume.py) validates the seed prefix, action count and scene trace. It saves the prefix with the model and evaluation fingerprints. On requeue it restores the counters, attempts the next reset and retains all raw logs. A restart reconstructs the simulator and planner, so matching seeds alone cannot establish bitwise reproducibility. [The trace audit](../../scripts/evaluate/native_rmbench_trace.py) checks the first two action chunks before eviction can influence a model read.

### Frozen selector and development diagnostic

The [fit](train/26598647/fit.json) used 200 demonstrations, four sampled histories per episode and 39,140 action queries. The 143,745-parameter network was initialized from scratch with seed 17. [Checkpoint selection](train/26598647/dev.json) compared epochs 1, 3 and 5 using 50 other demonstrations. The released base model already saw those episodes. Freeze epoch 3 for all tasks, SHA-256 `1733c0366566817450f86e5c74e9651c933e3a1483ba76ecce9e85c103ec9d85`.

| Demonstration task | FIFO action MSE | Selector action MSE | Rejected arrivals |
|---|---:|---:|---:|
| Observe and Pick Up | 0.000328 | 0.000458 | 175 / 1,216 |
| Put Back Block | 0.000130 | 0.000598 | 1,590 / 3,217 |
| Rearrange Blocks | 0.000212 | 0.004359 | 2,306 / 3,733 |
| Swap T | 0.001115 | 0.002401 | 1,381 / 3,143 |
| Swap Blocks | 0.000390 | 0.003095 | 3,291 / 5,763 |
| **Mean MSE and pooled rejections** | **0.000435** | **0.002182** | **8,743 / 17,072** |

[Episode records](train/26598647/dev_3.json) show that 497 of 498 evaluated windows changed. The selector rejected 51.2% of arrivals and the action error increased in all five tasks. A possible explanation is that a policy trained with a sliding window expects each position to represent a specific time lag. Retention changes that lag while keeping the learned position ranks fixed. A recency ablation would be needed to isolate that explanation. These figures measure normalized demonstration action error under greedy eviction. Only paired closed-loop execution measures robot success.

## SPACE on Assembly101

The [source and split audit](space.md) found three obstacles. Access to the official feature archive is gated, the public code lacks the latent dataset module, and the downstream decoder and evaluator are absent. Only 14 of the 62 public TSM validation recordings belong to SPACE validation. Use its participant partition. The primary measure is future-action negative log likelihood, separate from executed robot success.

## Decision rule

The requested external comparison includes all five tasks, even those insensitive to memory. [Roadmap qualification](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) remains a separate requirement for mechanism claims. Use disjoint development data to establish that alternative histories affect decisions and that the model can use them. Keep coadaptation separate. The [selector protocol](selector_protocol.md) accounts for the first affected action chunk at observation 60.
