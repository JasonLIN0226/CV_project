# Motion v2 · Who makes the subsequent evictions?

## Results on check2

**Fixed reservoir continuation gave the learned selector lower post-occlusion MSE than its own continuation.** With terminal-only supervision, the reduction was 2.0%, and the fixed-continuation selector kept both cue frames in 99.15% of runs. The direction held for all three seeds. Both arms deployed the learned network greedily.

| Training losses | Own continuation MSE | Reservoir continuation MSE | Reservoir minus own [paired 95% interval] | Both cue frames kept, own → reservoir |
|---|---:|---:|---:|---:|
| Final query only | 0.006518 | 0.006387 | −0.000131 [−0.000240, −0.000043] | 96.13% → 99.15% |
| 50% final, 50% earlier clocks | 0.006653 | 0.006441 | −0.000212 [−0.000403, −0.000054] | 94.66% → 99.25% |

**Where the difference arose.** In the terminal-only comparison, the selectors ended with the same two frames in 2,962 of 3,072 matched episode–seed runs. Among the remaining 110, the reservoir-trained selector alone kept both cues 101 times, the own-continuation selector alone kept them eight times, and neither did once. The 101 cases contributed −0.000137 to the overall −0.000131 MSE change. At earlier clocks, pricing the exact same candidates under the two suffixes gave disjoint sets of minimum-cost actions at 13,657 of 60,222 decisions (22.68%). Many different early preferences still produced the same final memory.

**Fit and transfer.** The own-continuation gradient reduced the final epoch’s mean training-batch stochastic risk further (0.007157 versus 0.007313, same direction for each seed). On check2, exact stochastic evaluation also favored reservoir-trained selectors by −0.000136 [−0.000244, −0.000048]. The reversal between training and check2 supports a difference in generalization on these scenes. It also persists when the evaluator uses the stochastic training policy. [Original fit logs](../motion_v2_stats_20261208/parts/) · [Reservoir fit, seed 17](train_reservoir_final_only_seed17.json)

**Scope.** Across all forecast clocks, the MSE changes were −0.000042 [−0.000123, +0.000037] and −0.000066 [−0.000158, +0.000009], respectively. The interaction between continuation choice and training-loss timing in terminal MSE was −0.000081 [−0.000207, +0.000032]. The cleanest finding is therefore improved cue retention and post-occlusion forecasting under fixed continuation on these previously examined scenes. This comparison isolates one feature of SPACE’s training target. [All endpoints and seeds](summary.json) · [Paired trajectories](fixed_check2.npz) · [Per-step study](../motion_v2_per_step_20261210/README.md)

The harder control question is whether a remembered physical interaction can improve a robot’s next action as its world model learns. [Robot simulation pilot and online protocol](../door_memory_feasibility_20261210/README.md)

## What SPACE does

SPACE already examines all feasible evictions at sampled decisions and scores the resulting memories against future latents. Its utility combines the immediate multi-horizon prediction error with the mean cost of a 32-update rollout under reservoir sampling. The two relative costs are standardized separately. A retrieval bank supplies utility estimates, and a predictive-state controller decides whether to override the reservoir default. [SPACE, sections 3.2–4.1](https://arxiv.org/html/2609.32592v1#S3.SS2)

## Matched experiment

We compare two learned Motion selectors. At a given training clock, both encounter memories induced by their own stochastic policy and consider all three possible drops. We change who makes subsequent drops when computing the cost assigned to the current action.

| Branch continuation | How a candidate is priced |
|---|---|
| Own selector | Exact expected remaining forecast cost under the current stochastic selector |
| Fixed reservoir | Exact expected remaining forecast cost under size-two reservoir sampling |

Both expectations are computed by dynamic programming on the same recorded trajectories. Both deployed policies are the same type of greedy neural selector. This control isolates the choice of continuation within our method. A full SPACE comparison would additionally require its retrieval bank, utility normalization, predictive-state controller and deployment procedure.

For episode $\xi$, let $d_t^\pi(s\mid\xi)$ be the probability that the learner reaches memory state $s$, and let $Q_t^\mu(s,e;\xi)$ be the cost of dropping $e$ and following $\mu$. Each update uses

$$
g_\mu=\mathbb{E}_\xi\sum_{t,s}d_t^\pi(s\mid\xi)\sum_e Q_t^\mu(s,e;\xi)\,\nabla_\theta\pi_\theta(e\mid s).
$$

Setting $\mu=\pi_\theta$ gives the exact gradient of the learner’s forecast risk. With $\mu$ fixed to reservoir sampling, the update still weights each decision by the current learner’s probability of reaching it. Training trajectories can diverge as the two selectors learn. The same-state diagnostic below removes that difference when comparing individual action rankings. [Theory, page 12](../../output/pdf/budgeted-memory-world-models-theory-expanded-with-section-23.pdf)

The primary endpoint is original post-occlusion query MSE for selectors trained on terminal loss. The secondary comparison repeats the continuation swap with the previously specified 50/50 terminal and earlier-forecast objective. Each comparison holds its predictor-call budget fixed by reusing the same position-error tables. We fix the frozen readers, four recent frames, two historical slots, stats network and normalization, fit scenes 0–511, seeds 17/29/43, 50 epochs, loss scaling and greedy deployment.

We evaluate the four policies on check2 (512 previously examined scenes, two siblings per scene). We report terminal MSE, mean MSE over all decision clocks, and final cue-pair retention. Paired pointwise 95% intervals resample entire scenes after averaging siblings and matched seeds. For the mechanism check we price *the same* candidate drops along the original selectors’ greedy trajectories under both continuations and count earlier decisions with disjoint sets of minimum-cost actions (absolute tie tolerance 0.00000001 MSE). At the last decision both continuations must agree.

Learning and counterfactual scoring happen offline on recorded physical trajectories. The deployed selector uses only causal inputs and keeps its weights fixed. The budget-two state graph makes exact credit practical here.

As a secondary diagnostic, both terminal-trained networks are also scored on check2 using their exact stochastic policy. Comparing this with greedy deployment distinguishes effects that survive the change in action rule.

## Position among memory methods

| Method | Signal for changing memory |
|---|---|
| [PaFu-KV](https://arxiv.org/html/2601.21896v1#S3.SS2) | A causal head estimates token salience using training targets derived from attention across past, present and future interactions. |
| [Learning-to-Memorize](https://arxiv.org/html/2611.01858v1) | A router learns to preserve full-context layer features and noise predictions with a sparse cache. |
| [SPACE](https://arxiv.org/html/2609.32592v1#S3.SS2) | Each feasible memory is scored using future latents. A fixed reservoir continuation supplies the rollout portion of its offline utility. |
| [MURL](https://arxiv.org/html/2612.04928v1#S3.SS3) | A learned selector samples its own sequences of token subsets. Changes in the loss on one video caption assign credit to successive compressions. |
| [Policy Forcing](https://arxiv.org/html/2612.03240v1#S4) | It samples counterfactual cache drops with shared generation noise. A quality reward and a learned critic supply action advantages. |
| [Future-Aware Recall](https://arxiv.org/html/2609.34677v1#S3) | The likelihood of the realized future supervises retrieval. Older items remain available in an episodic archive. |
| [State Space Attention](https://arxiv.org/html/2611.33625v1) | On difficult answer predictions it replays past evictions with a discarded chunk rescued, and uses successful substitutions to supervise retention. |
| [Young and Sutton](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/JoniPajarinen/RLPO2018_paper_7.pdf) | A policy gradient trains the importance weights of a reservoir for an agent using downstream task reward. |
| [Bhattacharjee et al.](https://proceedings.mlr.press/v167/bhattacharjee22a.html) | A learner with limited memory competes with memory-constrained experts. Its loss depends on whether the queried fact survived. |
| Our Motion selector | A forced drop is priced by the forecast errors reachable under its own stochastic future choices, integrated exactly on a fixed recorded trajectory. |

Own-policy learning and dense feedback each have prior examples. The specific contribution tested here is the choice of continuation in an exact calculation for irreversible predictive memory.
