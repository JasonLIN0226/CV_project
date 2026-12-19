# H · Online adaptation during fixture restoration

**The primary comparison was inconclusive.** Joint online updates improved destination success by 7.50 percentage points relative to compute-matched offline updates, with a paired 95% interval of [−3.61, +19.44]. Across the entire stream their difference was −0.09 points [−2.41, +1.94]. [Full results](online_results_26431468.md) · [Per-pair measurements](online_results_26431468.json)

| Policy | Initial source | Shifted kitchen | Back in source | Reward out of 72 |
|---|---:|---:|---:|---:|
| Frozen | 85.0% | 68.3% | 84.4% | 57.07 |
| Online selector | 73.9% | 75.8% | 67.8% | 52.20 |
| Offline selector | 74.2% | 68.1% | 72.2% | 51.47 |
| Online world model | 85.0% | 67.2% | 83.6% | 56.60 |
| Online joint | 74.2% | 74.4% | 67.5% | 51.87 |
| Offline joint | 75.6% | 66.9% | 73.9% | 51.93 |
| 15-byte site summary | 97.2% | 70.8% | 97.2% | 63.67 |

**Selector-only updates showed a more specific trade-off.** Online training beat equally costly offline selector updates by 7.78 points [0.28, 17.78] during the shift. It gained 1.02 points [−1.85, +3.61] overall against that comparator and lost 6.76 points [−9.26, −3.80] overall against frozen deployment. One pair alone had a 26.39-point destination gain. Treat these secondary intervals as exploratory, conditional on the three model seeds and five layout pairs, without multiplicity correction.

**The source decline started before the shift.** The online selector fell from 82.5% in the first eight visits to 63.3% in the last eight source visits. Its apparently rapid recovery in the shifted kitchen is partly a consequence of that low reference level. The source decline precludes a simple forgetting explanation. Changing the layout and request frequencies together prevents attributing performance to either alone. The world-model-only adapter changed seven commands across 1,080 paired seed–visit choices. The compact site summary earned the largest total reward.

Torch [preflight 26431246](online-26431246.log) verified the renderer. [Smoke test 26431466](online-26431466.log) checked exact risk and gradients against 19,683 deletion paths. Array 26431468 ran five 72-visit deployments. Every stream reproduced all 720 original offline forecasts for each seed before adapting. [Report 26431570](online-26431570.log) checked the pre-action records and 574 live restoration command cases, including 293 state changes. All outcomes agreed with the archived actuator transitions. Every active policy and its offline counterpart used 72 updates over 548 training examples per stream and seed.

## Scope

The [protocol](online_protocol.md) evaluates a working offline two-view system in the [existing cabinet and drawer simulator](../room_feedback_20261211/README.md). The original final-query policy restored 63.7% of requests against 50.0% with recent inputs. A 15-byte site map recovers every full-history forecast for this world model. This diagnostic can test between-episode learning under a layout and request shift. It cannot establish that a learned frame selector is necessary, or qualify a physical system-identification benchmark for F2.

The study uses the original CPU GLX renderer, raw RGB checkpoint, three selector seeds and five independent source–destination pairs. All methods share each late request, reset and supplied waypoints. The simulator verifies the command actually chosen by each arm. The evaluator compares the resulting state against the intact fixture. Only the chosen action and its binary reward supply a target for training. No confirmation layouts are accessed.

## How one outcome trains a sequential selector

The action \(a\) is 1 for open and 0 for closed. Given a verified action and restoration reward \(r\), the requested state is \(y=ra+(1-r)(1-a)\). This identity depends on binary outcomes and successful actuation. With uncertain actuation, the same reward could also result from a failed command.

For a terminal pair of retained views \(m\), let \(p_\psi(m)\) be the predicted probability that opening restores the requested site. Let \(P_\theta(m)\) be the probability of retaining that pair over all deletion sequences. After acting, the training process computes

\[
\mathcal L(\theta,\psi)=\sum_m P_\theta(m)\,[p_\psi(m)-y]^2 .
\]

The exact expectation covers all nine memory decisions. Deployment uses greedy deletions. A frozen RGB encoder provides the same features to every selector. The adaptive world model changes only the slope and bias of the forecast for each site. A missing site always gives probability 0.5. Alongside the four recent observations, each planner keeps two 12-float records and two clocks. This history would occupy 98 bytes with one-byte clocks. The Python implementation uses native integer indices. A separate eight-episode training buffer holds 5,776 data bytes plus two counters. The frozen controls and matched offline arms receive no deployment updates.

## Reproduction

Submit the [launcher](../../torch/room_online_roadmap.sbatch) from the synchronized Torch checkout. The [deployment code](../../scripts/evaluate/room_online_roadmap.py) records each probability and command before acting. The [analysis](../../scripts/aggregate_results/room_online_roadmap.py) reconstructs the pre-action digest, checks all rewards against reached states and requires complete matched streams with the intended compute.

```bash
sbatch --account=torch_pr_147_courant --partition=cs torch/room_online_roadmap.sbatch check
sbatch --account=torch_pr_147_courant --partition=cs torch/room_online_roadmap.sbatch test
sbatch --account=torch_pr_147_courant --partition=cs --array=0-4 torch/room_online_roadmap.sbatch run
sbatch --account=torch_pr_147_courant --partition=cs torch/room_online_roadmap.sbatch report ARRAY_JOB_ID
```

Run each stage only after its predecessor passes. The single-visit test repeats a development example solely to verify software and is excluded from the measured streams. Each result has its own job-specific output.
