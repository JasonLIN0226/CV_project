# Research protocol — Learning to Manage Context in Pretrained World Models

**TL;DR** Can a pretrained world model that sees only recent frames learn which past physical experiences to keep and how to use them? Start three studies in parallel. Test annotation-free memory acquisition, diagnose long-horizon learning, and establish whether observable history changes which physical action succeeds. Measure success on unseen physical configurations as the primary outcome. [Execution order](#13-execution-order)

The [experiment evidence index](../runs/roadmap_20261212/README.md) links each question to its results, scope and remaining prerequisites.

## Contents

- [0. Research objective](#0-research-objective)
- [1. Theoretical framework](#1-theoretical-framework)
- [2. Systematically organize the design space](#2-systematically-organize-the-design-space)
- [3. Proposed method](#3-proposed-method)
- [4. Experiment A — Can a pretrained world model acquire long-term memory?](#4-experiment-a--can-a-pretrained-world-model-acquire-long-term-memory)
- [5. Experiment B — How should the memory selector be trained?](#5-experiment-b--how-should-the-memory-selector-be-trained)
- [6. Experiment C — Predictor and memory coadaptation](#6-experiment-c--predictor-and-memory-coadaptation)
- [7. Experiment D — When should the model receive feedback?](#7-experiment-d--when-should-the-model-receive-feedback)
- [8. Experiment E — Physical intelligence benchmark](#8-experiment-e--physical-intelligence-benchmark)
- [9. Experiment F — Does better memory improve physical decisions?](#9-experiment-f--does-better-memory-improve-physical-decisions)
- [10. Experiment G — Memory representation and scalability](#10-experiment-g--memory-representation-and-scalability)
- [11. Experiment H — Online memory learning](#11-experiment-h--online-memory-learning)
- [12. Experimental standards](#12-experimental-standards)
- [13. Execution order](#13-execution-order)
- [14. Intended research contributions](#14-intended-research-contributions)

## 0. Research objective

### Central research question

> How can we equip a pretrained world model with the ability to manage its historical context during downstream rollouts, selectively retaining and utilizing information that improves future prediction and physical decision-making under a bounded context budget?

### Central hypothesis

> A pretrained world model can acquire useful long-term memory through downstream learning of what historical evidence to retain and how to exploit it. We investigate the conditions under which these capabilities emerge and whether they improve physical decision-making.

The first paper tests three claims. A short-context model can benefit from past observations beyond what extra training alone provides. Our selector can outperform other trained memory policies at the same budget. Better use of history can improve physical action selection. Test each claim separately. Whether the selector and predictor need to adapt together is an empirical question.

### Diagnose four possible failures

| Failure | Diagnostic question | First comparison |
|---|---|---|
| Representation | Can the available features reveal the relevant physical difference? | Recent vs. full observable history on held-out families, with privileged state as a diagnostic ceiling |
| Retention | Does the selector admit useful evidence and keep it until needed? | Acceptance, survival and action costs under natural and protected continuations |
| Utilization | Can the predictor exploit the evidence when supplied? | Correct, missing and mismatched history with the same reader and recent inputs |
| Objective mismatch | Does improved prediction change which action succeeds? | Prediction error, decision regret and executed success on identical physical scenarios |

Failure at one stage can hide success at the next. Establish that the evidence is observable and matters for decisions before attributing poor control to the selector.

### Motivation

Many pretrained world models operate on a limited temporal window. This is sufficient when recent observations contain all the information necessary to predict future dynamics.

However, physical environments frequently exhibit partial observability. Relevant information may have been observed considerably earlier, as in the following examples.

- An object's response to a previous physical interaction.
- The location of an object before occlusion.
- The mechanical properties of a previously manipulated object.
- Changes to an environment caused by earlier actions.
- Physical relationships between objects that are no longer simultaneously visible.

Simply increasing the context window introduces additional computational costs and does not guarantee that the model can identify and exploit relevant historical information.

We aim to develop a method that allows an existing world model to acquire this capability during downstream deployment.

### Desired properties

The proposed method should ideally satisfy seven requirements.

1. Work with pretrained world models that originally accept only recent observations.
2. Operate under a fixed memory and inference budget.
3. Learn without explicit annotations identifying important historical events.
4. Support sequential, irreversible memory decisions.
5. Require minimal modification to the pretrained world model.
6. Generalize across physical environments and downstream tasks.
7. Support offline training and subsequent online adaptation.

Treat these as research objectives whose feasibility must be established experimentally.

## 1. Theoretical framework

### 1.1 Problem formulation

Consider a partially observable physical environment

$$
s_{t+1}\sim P(s_{t+1}\mid s_t,a_t),
\qquad
o_t\sim P(o_t\mid s_t).
$$

The complete observable history is

$$
h_t=(o_0,a_0,\ldots,a_{t-1},o_t).
$$

A pretrained world model $f_{\phi_0}$ receives a recent context of length $R$,

$$
C_t=(o_{t-R+1:t},a_{t-R+1:t-1}),
$$

and predicts future observations or representations given planned actions

$$
\hat y_{t+1:t+H}
=
f_{\phi_0}(C_t,a_{t:t+H-1}).
$$

We introduce a bounded historical memory

$$
M_t,\qquad \operatorname{size}(M_t)\leq B.
$$

A memory policy updates it sequentially

$$
d_t\sim\pi_\theta(d_t\mid M_{t-1},C_t,x_t),
$$

$$
M_t=U(M_{t-1},x_t,d_t),
$$

where $x_t$ represents historical information leaving the recent context window.

The memory-augmented world model becomes

$$
\hat y_{t+1:t+H}
=
F_{\phi_0,\psi}
(C_t,M_t,a_{t:t+H-1}),
$$

where $\psi$ represents additional trainable parameters responsible for integrating historical information.

The overall optimization problem is

$$
\min_{\theta,\psi}
\mathbb E
\left[
\sum_{t=1}^{T}w_t
\ell_t(F_{\phi_0,\psi},M_t)
\right]
$$

subject to

$$
\operatorname{size}(M_t)\leq B,
\qquad
\operatorname{Compute}(F_{\phi_0,\psi})\leq K.
$$

Here $T$ is the episode length, $H$ is the forecast horizon, $w_t$ is the weight of query $t$, $\ell_t$ is its downstream loss, and $K$ is the inference compute budget. Initially, keep $\phi_0$ frozen.

### 1.2 Research decomposition

The framework should distinguish five fundamental questions.

| Research question | Mathematical component |
|---|---|
| What information should be remembered? | $\ell_t$ and $w_t$ |
| How should information be represented? | $M_t$ |
| How should memory be updated? | $U,\pi_\theta$ |
| How should the predictor utilize memory? | $F_{\phi_0,\psi}$ |
| How should the system learn? | Optimization of $\theta,\psi$ |

This decomposition should accommodate both frame-based memory and learned latent memory.

### 1.3 Define the value of memory

For a candidate retention decision $d$, define its expected downstream cost under continuation policy $\mu$

$$
Q_t^\mu(h_t,M_{t-1},d)
=
\mathbb E_\mu
\left[
\sum_{k=t}^{T}w_k\ell_k
\mid h_t,M_{t-1},d_t=d
\right].
$$

The relative benefit of choosing $d_1$ over $d_2$ is

$$
\Delta_t^\mu(d_1,d_2)
=
Q_t^\mu(d_2)-Q_t^\mu(d_1).
$$

Five factors determine the value of historical information.

- The information already retained.
- Subsequent memory decisions.
- The predictor's ability to exploit retained information.
- Future physical actions and prediction queries.
- The downstream objective.

### 1.4 What objective makes a memory useful?

**Prediction service.** Specify the distribution of future requests, including query times, commanded actions, horizons, targets and scoring rules. For each request, compare the deployed forecast under bounded memory with the best forecast from the entire observable history. When the requests and trajectory distribution are fixed independently of the writer, the full-history reference risk is constant across writers. Minimizing excess risk and minimizing expected prediction error then give the same ordering. A fixed horizon is justified to the extent that it captures actual requests. Different users of the same world model can legitimately prefer different memories. See [theory §§1–3](budgeted-memory-world-models-theory-expanded.tex#L69).

**A single physical decision.** Fix the goal distribution, feasible actions, continuation and pre-decision histories. Write \(q_a(H)=\mathbb E[U_a\mid H]\) for the expected utility of imposing action \(a\) given all observable history, including the goal when revealed. Let \(d_F(R,M)\) be the action the deployed planner chooses with the fixed world model. A decision objective under the same budget is

$$
\min_{\pi:\,b(M_t)\le B\;\forall t}
\mathbb E\left[\max_a q_a(H)-q_{d_F(R,M)}(H)\right].
$$

The first term is common to every writer. Under the [information assumptions in §23](budgeted-memory-world-models-theory-expanded.tex#L845), minimizing this regret maximizes that planner's expected utility. A retained detail helps only to the extent that the planner uses it to make a better choice. For repeated control that changes subsequent histories, evaluate expected task return under the induced trajectory distribution, as in [F2](#f2-compare-supervision-objectives). A fixed log may lack the outcomes of actions the planner would choose.

**Why forecast MSE can disagree.** Suppose a past observation reveals two independent fair signs \(X,Y\). A one-bit writer can save either sign. A later prediction target is \((10X,Y)\) and the task succeeds if the chosen sign equals \(Y\). With conditional-mean prediction, keeping \(X\) gives coordinate-averaged MSE \(1/2\) and chance success. Keeping \(Y\) gives MSE \(50\) and perfect success. The ranking reverses even with ideal decoding. The target's coordinate scales and its relation to the task matter as much as the horizon. [Theory §§24 and 27](budgeted-memory-world-models-theory-expanded.tex#L882) state the extra conditions for transferring predictive guarantees to decisions.

The +6/+12 comparison tests a specified prediction problem. It does not determine the correct deployment objective. B isolates how a given objective is optimized. D tests weighting and sampling. E and F check whether the information can change an action and then compare supervision by forecast error and decision regret on qualifying tasks.

## 2. Systematically organize the design space

Before implementing additional methods, organize the existing methods and related literature according to the following dimensions.

| Dimension | Alternatives |
|---|---|
| Memory representation | Raw observations, frame embeddings, latent states, compressed tokens |
| Memory architecture | Explicit buffer, recurrent state, external memory, hybrid |
| Memory update | FIFO, reservoir, salience, learned eviction, learned compression |
| Memory integration | Concatenation, cross-attention, residual adapter, recurrent conditioning |
| Supervision target | Attention, full-context imitation, observed future, downstream reward |
| Query weighting | Terminal, uniform, event-based, deployment-dependent |
| Credit horizon | Immediate, truncated, full horizon |
| Continuation policy | Fixed heuristic, learned policy, optimal continuation |
| Optimization | Soft-label imitation, cost regression, direct expected risk |
| Computation | Exact DP, sampled rollouts, learned critic |
| Training distribution | Fixed histories, current-policy histories |
| World-model training | Frozen, adapter training, joint fine-tuning |
| Environment interaction | Offline, online |

Avoid equating teacher–student training with fixed continuation or RL with a particular computational algorithm.

These are independent design choices that can be combined.

### Literature mapping

Include existing work from the following families.

- Frame-selection methods.
- Attention-based context pruning, including PaFu-KV.
- Full-context imitation methods, including Learning-to-Memorize.
- Prediction-based memory valuation, including SPACE.
- Learned latent memory and recurrent world models.
- Memory compression and token aggregation.
- Online system identification.
- Decision-aware and value-aware world-model learning.

For every method, identify its assumptions, optimization target, memory budget, inference requirements and reported limitations.

The purpose is to establish precisely which combination of capabilities remains insufficiently studied.

## 3. Proposed method

Develop a modular memory system consisting of three components.

### 3.1 Architecture

~~~text
                       Observation stream
                               │
                               ▼
                    Recent context window
                               │
                     Evicted observations
                               │
                               ▼
                       Memory selector
                               │
                               ▼
                   Bounded historical memory
                               │
                               ▼
                        Memory adapter
                               │
                               ▼
 Planned actions ───► Pretrained world model
                               │
                               ▼
                       Future predictions
                               │
                               ▼
                     Planner / Controller
                               │
                               ▼
                      Physical environment
                               │
                      Observed outcomes
                               │
                  ┌────────────┴────────────┐
                  ▼                         ▼
           Selector learning         Adapter learning
~~~

### Component A — Memory selector

The selector determines what information should survive when the memory budget is exhausted.

For the initial implementation, use discrete frame retention.

When a new observation enters a full memory,

$$
\mathcal P_t=M_{t-1}\cup\{x_t\}.
$$

The selector assigns an eviction probability to every candidate

$$
\pi_\theta(d=i\mid\mathcal P_t,C_t)
=
\frac{\exp(z_i/\tau)}
{\sum_j\exp(z_j/\tau)}.
$$

Here $z_i$ is the deletion logit and $\tau$ is the softmax temperature. The resulting memory is

$$
M_t=\mathcal P_t\setminus\{x_i\}.
$$

Give the selector access to the following inputs.

- Candidate frame representations.
- Relationships between candidate frames.
- Recent observations.
- Historical actions.
- Temporal distances.
- Downstream goals when available.

All inputs must be causally available at the decision time.

### Component B — Memory adapter

The adapter enables a pretrained world model to utilize information outside its original temporal window.

Investigate three implementations.

| Adapter | Implementation | Purpose |
|---|---|---|
| Input replacement | Replace selected recent-context positions with historical information | Establish a training-free baseline |
| Residual adapter | Predict corrections to the pretrained model's output | Minimal architectural modification |
| Cross-attention adapter | Allow intermediate model features to attend to historical memory | Richer integration |

Start with the residual adapter. Write $A_t=a_{t:t+H-1}$ for the planned action sequence.

$$
\hat y_t=
f_{\phi_0}(C_t,A_t)
+
g_\psi(C_t,M_t,A_t).
$$

Initialize the residual output layer at zero.

This ensures that the initial augmented model reproduces the pretrained predictor.

Train the adapter using observed future targets

$$
\mathcal L_{\mathrm{adapter}}
=
\mathbb E
\left[
\|\hat y_t-y_t\|^2
\right].
$$

Introduce memory dropout and empty-memory examples so that the adapter can learn when historical information is unhelpful.

### Component C — Memory learning algorithm

Investigate a staged training procedure.

1. Train the memory adapter on diverse historical contexts.
2. Initialize the selector using counterfactual deletion costs.
3. Optimize the selector under its own future memory decisions.
4. Gradually sharpen the stochastic selector where beneficial.
5. Adapt the predictor to the resulting memory distribution.
6. Optionally continue learning during downstream interaction.

Test the contribution of each stage with an ablation. Retain a simpler method when it performs equally well. Online adaptation is a follow-up study.

## 4. Experiment A — Can a pretrained world model acquire long-term memory?

**P0 — Start in parallel with Experiment B and physical qualification in E and F1.**

Our existing PushT and Motion predictors already receive historical information during their original training. Some training conditions also use oracle-selected cues.

Consequently, the current experiments establish that memory selection matters when the predictor already possesses a history-reading capability. They do not yet establish that we can retrofit this capability onto a conventional short-context model.

### A1. Construct the pretrained baseline

For both Motion and PushT, train or obtain a predictor with the following properties.

- Receives only the most recent $R$ observations.
- Receives the corresponding actions and planned future actions.
- Has no historical-memory input.
- Receives no oracle cue annotations.
- Uses the same visual backbone as the existing experiments.

Freeze this predictor before adding memory.

#### Remove privileged preprocessing

The [existing PushT training code](../src/bounded_memory/environments/pusht/train_pusht_cog_predictor.py#L55) amplifies differences between matched siblings in both the input PCA and the output basis. The [training sampler](../src/bounded_memory/environments/pusht/train_pusht_cog_predictor.py#L38) also includes marker-selected memories. Keep these artifacts for the historical comparison in B. Build separate inputs and checkpoints for the annotation-free study.

1. Split by physical family before fitting preprocessing. Use family identifiers only to group splits, pair evaluations and estimate uncertainty.
2. Fit normalization and input projections on ordinary training observations. Fit the output basis on individual observed future targets. Remove sibling differencing, special rescaling and oversampling of informative frames.
3. Exclude marker locations, hidden parameters, oracle-selected histories and evaluation-only files from fitting, initialization and model selection. Apply the same separation to Motion. Any warm start must be generated from the permitted training data.
4. Rebuild the reader and all dependent tables. Verify that training still runs with the privileged metadata unavailable. Evaluate with the original target units shared across arms, so changing PCA cannot change the scoring metric.

### A2. Compare memory integration methods

| Arm | Pretrained predictor | Historical memory | Additional training |
|---|---|---|---|
| A0 | Frozen | None | None |
| A-empty | Frozen | Always empty during training and evaluation | Same residual adapter, capacity and updates as A2–A4 |
| A1 | Frozen | FIFO | Input replacement only |
| A2 | Frozen | Random | Residual adapter |
| A3 | Frozen | FIFO | Residual adapter |
| A4 | Frozen | Learned selector | Residual adapter |
| A5 | Frozen | Learned selector | Cross-attention adapter |
| A6 | Frozen | Full history | Adapter |
| A7 | Trainable | Learned selector | Joint fine-tuning |

Use identical initialization, recent inputs, planned actions, targets, batch order and update budgets for A-empty and the shared residual adapter. A-empty receives masked, zero-filled slots of the same shape, with no episode-specific timestamps or slot metadata. Train the shared adapter on diverse causal histories with memory dropout, freeze it, and evaluate arms A2–A4 with exactly the same weights. Use a separate common reader for each other adapter architecture.

| Effect | Planned comparison | Interpretation |
|---|---|---|
| Additional capacity and training | A-empty vs. A0 | How much improvement is possible without history? |
| Access to history | A2 and A3 vs. A-empty | Does ordinary historical input add value? |
| Dependence on memory content | Same frozen adapter with correct, masked and shuffled memories | Does the prediction actually use episode-specific evidence? |
| Learned selection | A4 vs. A2, A3 and the strongest budget-matched rule | Does choosing what to retain improve over simpler strategies? |

Use shuffled memories matched in age and slot count. Include oracle-selected histories only as diagnostics. A6 is a full-history reference with a larger context budget. Allow method-specific reader adaptation only after the shared-reader comparisons.

### A3. Evaluation

Measure the following outcomes.

- Future prediction MSE.
- Improvement over the original pretrained predictor.
- Improvement over FIFO and random memory.
- Performance relative to full history.
- Trainable parameter count.
- Additional inference latency.
- Memory footprint.
- Performance on observations where history is unnecessary.

A successful adapter should improve history-dependent predictions while minimizing degradation on ordinary short-context predictions.

### Independent pretrained model confirmation

**P1.** Select an independently pretrained, short-context world model before examining confirmation results. Document its training provenance, native context length, action interface, accessible features and frozen parameters. Check that the unmodified model can predict local dynamics in the target domain. Then repeat A0, A-empty, random, FIFO and learned retention with the same downstream data and budget. Report task success, forecast error and added cost. Restrict generality claims to the models tested.

## 5. Experiment B — How should the memory selector be trained?

**P0 — Use the existing PushT setup to isolate optimization effects.** Repeat any promising intervention with the annotation-free inputs from A before drawing conclusions about the proposed method.

### B1. Existing evidence

Use the current [exact DP report](../runs/pusht_exact_dp_all_clocks/README.md) as the reference.

| Method | Clean final MSE | Distractor final MSE |
|---|---:|---:|
| Original soft-label training | 0.417 | 0.380 |
| Exact DP, terminal | 0.417 | 0.509 |
| Exact DP, per-step | 0.622 | 0.569 |

The table reports greedy deployment on reused validation families. The original recipe also changes the starting policy, state distribution and continuation. These rows do not isolate the effect of soft labels versus direct optimization. In the matched DP comparison, per-step training improved early forecasts and worsened final forecasts. The paired intervals for the combined loss included zero in both variants.

In the [seed breakdown](../runs/pusht_exact_dp_all_clocks/README.md#L40), clean final-only seed 17 achieved 0.4175 greedy MSE and 0.6219 expected stochastic MSE. With distractors, the greedy final-only policy retained the cue in every episode for seed 43 and in none for seeds 17 and 29. Both reader and selector varied across seeds. These observations motivate testing temperature and initialization separately.

### B2. Initialization and temperature

Run the following factorial experiment.

| Arm | Initialization | Optimization | Temperature |
|---|---|---|---|
| B0 | Teacher-pretrained | No further updates | Fixed |
| B1 | Random | Exact expected risk | Fixed |
| B2 | Random | Exact expected risk | Annealed |
| B3 | Teacher-pretrained | Exact expected risk | Fixed |
| B4 | Teacher-pretrained | Exact expected risk | Annealed |

Run B1–B4 with both terminal-only and mixed objectives. The mixed objective assigns half the weight to the final query and divides the other half equally across earlier queries. For each objective use the same fixed-survivor soft-label checkpoint for B0, B3 and B4 within each seed. Share random starts between B1 and B2.

#### Fixed configuration

| Parameter | Value |
|---|---|
| Datasets | PushT v5b, v5c |
| Recent context | 4 frames |
| Historical memory | 2 frames |
| Training episodes | 2,880 |
| Selector width | 256 |
| Learning rate | $10^{-3}$ |
| Optimizer | AdamW |
| Batch size | 64 episodes |
| Fine-tuning epochs | 30 |
| Gradient clipping | 1.0 |

Use a constant temperature of $1$ or an exponential schedule

$$
\tau_e=\max(0.1,10^{-e/29}).
$$

Index training epochs by $e=0,\ldots,29$. Evaluate each checkpoint under stochastic selection at the training temperature and common temperatures of 1, 0.3 and 0.1, then under greedy deployment. At fixed logits, any positive temperature preserves the greedy choice. Annealing during training can improve survival or reinforce an early mistake. Track how often the policy assigns over 95% probability to a deletion with higher expected cost than another feasible choice, and how often it recovers.

Start with one frozen reader and selector seeds 17, 29 and 43. Then cross the three reader seeds with the three selector seeds under a common software and hardware configuration. Pair minibatch order, evaluation families and training budget within each comparison.

Include an equal-total-compute control accounting for teacher pretraining.

#### B2a. Does switching from supervision to RL improve the same selector?

**First priority.** Compare three endpoints for each frozen reader, selector seed and feedback schedule. Start with the archived supervised selector B0. Keep a copy unchanged. Continue one copy on B0's final training pools and fixed-survivor soft deletion labels with cross-entropy (CE). Fine-tune another copy by differentiating exact expected prediction loss through the selector's own future deletions (DP). Reconstruct the supervised data from training trajectories only and check the saved weights. Start both continuations from the saved B0 tensors with fresh AdamW. Keep the reader, available observations, memory budget, data split and greedy deployment fixed. Evaluate the last checkpoint. No additional predictor calls are needed for the continuations.

The primary contrast is **DP minus continued CE**, with final-query feedback. Compare each to B0 separately and repeat with mixed feedback. An improvement over B0 alone cannot establish a benefit from switching objectives. The comparison includes the change in which memory states receive training weight. It does not identify a pure loss-function effect. The earlier control giving a random start the cost of pretraining answers a separate question.

| Development study | Matched work after B0 | Paired endpoint |
|---|---|---|
| [AI2-THOR](../runs/room_supervised_continue_20261212/protocol.md) | 360 updates × 10,560 three-way pools, same selector linear MACs and clipping. Also continue CE with the original 1,024-pool batches and no clipping at the same pool budget. | Greedy restoration success by task, higher is better. Also report final and early Brier error and goal-view retention. |
| [PushT v5b and v5c](../runs/optimization_continue_20261212/protocol.md) | Match the selector linear MACs of 1,350 DP updates to the nearest supervised pool, accounting for DP's shared projections. Report actual update counts. | Final prediction MSE by variant, lower is better. Pair by physical family and average matched reader and selector seeds. |

Count forward and backward linear multiply–accumulates (MACs). Report timing separately because optimizer work, dynamic programming and data preparation differ. Give paired 95% intervals over rooms or families. These are development comparisons. Keep confirmation families untouched.

[Household results](../runs/room_supervised_continue_20261212/README.md) · [PushT results and coverage](../runs/optimization_continue_20261212/README.md) · [Mixed-feedback results on two PushT readers](../runs/optimization_continue_20261212/interim_dense.md) · [Post-hoc household comparison under stochastic deployment](../runs/room_supervised_continue_20261212/stochastic.md). The stochastic rescore uses the same checkpoints and integrates deletion probabilities at temperature 1. Greedy deployment remains the primary endpoint.

#### B2b. Does the RL advantage follow the feedback schedule or the starting selector?

Cross **both** archived supervised starts with **both** fine-tuning objectives on PushT v5b and v5c. Each cell compares continued supervised cross-entropy (CE) and fixed-temperature exact DP (B3) against the unchanged starting weights. B2a tested the diagonal only.

| Initial supervised checkpoint | Final-only fine-tuning | Mixed fine-tuning |
|---|---|---|
| Final-only | CE and DP | CE and DP |
| Mixed | CE and DP | CE and DP |

Within a start, use identical checkpoint tensors and the original accumulated supervised training pools. Recompute the fixed-survivor soft labels for the requested objective on those same pools. Use the same permutations across objectives within each training rule. DP differentiates through every reachable memory and the selector's own subsequent deletions. Mixed assigns half the weight to the final query and the other half evenly across earlier queries. Keep the world model frozen and follow the [matched compute, pairing and replay rules](../runs/optimization_crossover_20261212/protocol.md). Use no confirmation families.

Define the RL gain as \(G_{s,o}=\mathrm{MSE}_{\mathrm{CE},s,o}-\mathrm{MSE}_{\mathrm{DP},s,o}\) for start \(s\) and fine-tuning objective \(o\). Positive values favor DP. The primary endpoint is greedy final MSE. Measure the mixed minus final-only change in gain **within each start**, the mixed-start minus final-start change **within each objective**, their averages and the interaction. Pair contrasts by physical family on a common seed grid within each rendering. Report both methods against unchanged B0, early and mixed MSE, and cue retention.

If gains follow the objective across both starts, inspect whether early and final errors trade off. If they follow the starting selector across both objectives, inspect starting error and the improvement over B0. A start effect also includes differences in the original supervised pools. Neither effect by itself proves a mechanism. Keep the [crossover results](../runs/optimization_crossover_20261212/README.md) separate from the original B2a comparison.

**Development outcome.** The [completed grid](../runs/optimization_crossover_20261212/cross_both_omit.md) shows an interaction. Mixed feedback gives DP its largest final-MSE advantage from the stronger final-only checkpoint. Continued CE exchanges more final accuracy for early accuracy. With distractors and a final-only start, DP also reduces 50/50 mixed MSE versus CE by 0.01005 [0.00195, 0.01796] and versus unchanged B0 by 0.02168 [0.01391, 0.02971]. The [rebuilt sensitivity analysis](../runs/optimization_crossover_20261212/cross_both.md) preserves the conclusion. The [repeatability audit](../runs/optimization_crossover_20261212/repeatability.md) found the earlier clean mixed-start improvement unstable.

### B3. Long-term credit assignment

Investigate whether useful information receives sufficient credit to survive.

Let

$$
p_k=P(\text{survive decision }k
\mid\text{previous survival}).
$$

Then

$$
S_{t:T}=\prod_{k=t+1}^{T}p_k.
$$

With uniform deletion from three candidates,

$$
S_{t:T}=(2/3)^{T-t}.
$$

For forty subsequent decisions,

$$
S_{t:T}\approx9\times10^{-8}.
$$

This calculation concerns one cue that cannot be recovered once deleted. An earlier prediction can still reward it, other observations may carry equivalent evidence, and multiple actions may preserve it. Small survival probability alone cannot establish a vanishing gradient.

#### Measure the source of weak credit

Fix the logged trajectories, predictor and query weights. Let $u$ index a decision node at time $t$ identified by the episode and incoming memory. Let $\rho_t^\pi(u)$ denote its probability under the data distribution and policy. The episode identifier indexes the calculation and is hidden from the selector. For legal deletion $d$, let $z_t(u,d)$ be its logit and define

$$
\pi_t(d\mid u)=\operatorname{softmax}_d(z_t(u,\cdot)/\tau),
\qquad
V_t^\pi(u)=\sum_d\pi_t(d\mid u)Q_t^\pi(u,d).
$$

Here $Q_t^\pi$ includes the current weighted forecast cost and all later weighted costs under the same selector. For the expected loss $J$ in Section 1, treating each node's logits as independent coordinates gives

$$
\frac{\partial J}{\partial z_t(u,d)}
=
\frac{\rho_t^\pi(u)\,\pi_t(d\mid u)}{\tau}
\left[Q_t^\pi(u,d)-V_t^\pi(u)\right].
$$

This follows by differentiating the local softmax expectation and weighting it by the probability of reaching the node. A negative centered cost favors increasing that logit under gradient descent. Shared network parameters combine contributions across nodes,

$$
\nabla_\theta J=\sum_{t,u,d}
\frac{\partial J}{\partial z_t(u,d)}\,\nabla_\theta z_t(u,d).
$$

Contributions can cancel. Report both the local terms and the resulting parameter gradient before clipping. Verify both on short episodes by enumerating all paths.

| Possible bottleneck | Measurement | Interpretation |
|---|---|---|
| State occupancy | Forward DP reach probability $\rho_t^\pi(u)$ and total mass of states containing evidence | Does the policy reach the states where keeping evidence matters? |
| Action probability | Probability of each legal deletion and total probability of keeping the evidence | Does the policy give a useful choice enough probability to learn from it? |
| Relative action cost | Backward DP centered cost $Q_t^\pi(u,d)-V_t^\pi(u)$, separated into early and final terms | Do later deletions erase the value of keeping evidence now? |

At initialization and after epochs 1, 2, 5, 10, 15, 20, 25 and 30, save the factors, their signed product divided by temperature, absolute magnitudes, gradient norms, entropy, cue acceptance, conditional survival and terminal retention. Report by delay and seed, alongside stochastic and greedy losses. Sum contributions at the node level before averaging over families.

Compare naturally visited states with a fixed panel of candidate pools across checkpoints. Forced pools reveal conditional costs and probabilities even when natural reach is tiny. Use actual reach probabilities for gradient estimates. Use cue identities only in diagnostics.

### B4. Counterfactual survival intervention

The [clean PushT intervention](../runs/pusht_exact_dp_all_clocks/README.md#where-the-final-credit-goes) measures the reduction in mixed loss from keeping the last cue instead of dropping it, averaged over the two ways to keep it. These are training episodes with a standardized pool of frames 0, 1 and the last cue.

| Continuation | Benefit of retaining the cue under mixed loss |
|---|---:|
| Learned per-step policy | −0.0035 |
| Guaranteed subsequent survival | +0.0704 |

Extend this experiment using

$$
\mu_\lambda
=
(1-\lambda)\pi_\theta+
\lambda\pi_{\mathrm{protect}},
$$

where $\pi_{\mathrm{protect}}$ prevents subsequent deletion of the cue and renormalizes the remaining probabilities, with

$$
\lambda\in\{0,0.25,0.5,0.75,1\}.
$$

Estimate the relationship between subsequent survival and the current retention advantage.

Repeat the intervention across four conditions.

- Standardized candidate pools.
- Naturally visited memory states.
- Different memory horizons.
- Different memory budgets.

Hold the initial pool, reader and physical trajectory fixed. Record the early penalty, final benefit and combined change separately. A sign change under protection supports a dependence on later decisions. It does not establish what caused training to converge or how a deployable selector would perform.

Use oracle information exclusively for diagnosis.

### B5. Optimization objective comparison

Hold the state distribution and estimated action costs fixed within each comparison.

Compare three optimization objectives.

1. Soft-label imitation.
2. Action-cost regression.
3. Expected-cost minimization.

For soft-label imitation,

$$
\mathcal L_{\mathrm{CE}}
=
-\sum_a
\operatorname{softmax}(-Q/\beta)_a
\log\pi_\theta(a\mid s).
$$

For expected-cost minimization,

$$
\mathcal L_{\mathrm{risk}}
=
\sum_a\pi_\theta(a\mid s)Q_a.
$$

Separately compare continuation policies used to calculate $Q_a$.

- Fixed survivors.
- Reservoir sampling.
- Current stochastic selector.
- Optimal continuation as an oracle diagnostic.

Treat fixed-continuation updates as surrogates for current-policy training. With current-policy reach weights and costs, the local risk update with both quantities held constant during differentiation gives the gradient in B3. Alternatively, differentiate the complete DP objective once. This gradient targets stochastic expected cost. Measure greedy performance separately.

### B5a. Direct comparison with SPACE

Include [SPACE](https://arxiv.org/html/2609.32592v1#S3.SS2) as a direct predictive-eviction baseline. On PushT, use the [pinned controller and protocol](../runs/space_pusht_20261212/README.md) with the original frozen reader. Separate the matched reservoir-continuation ablation in B5 from the full controller, which also needs a training-only utility bank, a slow predictive basis and a rule for overriding the reservoir decision.

The main comparison uses the published reservoir continuation. Also evaluate the uniform subsequent deletions in the released rollout routine and a short-warmup sensitivity. Report controller activity, bank size, persistent episode state, prediction calls, and per-update compute. SPACE reads action-conditioned forecasts at eviction time. Our selector needs neither a candidate forecast nor an external retrieval bank to choose a deletion. This is a difference in deployment requirements. Speed, accuracy and generalization require separate evidence.

### B5b. Does reader quality change the value of observed outcomes?

Cross the supervision target (observed outcome or full-prefix forecast imitation) with four frozen, ordinary RGB readers on the same [AI2-THOR development replay](../runs/room_reader_quality_matched_20261212/protocol.md). Use the early and original readers, training-only horizontal flips, and a scalar calibration fitted with out-of-fold training-room logits. No reference images or room-specific calibration are available at deployment. Measure reader quality by full-prefix and single-view Brier scores before interpreting selector differences.

Keep selector inputs from the original reader. Within each training reader and initialization, match the exact DP, terminal feedback, training order, budget and evaluation requests. Use random starts for the clean target contrast and report shared supervised starts separately. Rescore each greedy history with every deployment reader. Compare the outcome-minus-imitation success gap across training readers with the deployment reader fixed, then vary the deployment reader with histories fixed. Give paired room-level uncertainty for changes in the gap. This separates how a reader prices memories in training from how well it uses them at deployment. It does not assume the four readers form an ordered quality scale.

[Reader quality and paired target comparisons](../runs/room_reader_quality_matched_20261212/README.md) · [All training and deployment reader combinations](../runs/room_reader_quality_matched_20261212/summary.json)

### B6. Test a curriculum over retention delays

If coordination across decisions limits learning, starting with shorter delays may teach a policy to preserve useful observations before the required delay grows.

1. Construct matched training variants with increasing numbers of intervening memory decisions. Use the simulator schedule to vary the neutral gap between exploration and query. Preserve the physical probe, recent query context, candidate actions and final outcomes. Verify these matches by replay. Split by family before making variants. Keep cue labels out of training.
2. Compare full delay throughout, increasing delay and a shuffled schedule containing exactly the same examples and delay counts as the increasing schedule. Use five six-epoch blocks with delays of 5, 10, 20, 40 and the full delay when feasible. If the maximum is shorter, predefine distinct attainable delays. Give the two variable schedules the same final full-delay block.
3. Start with arm B1 under the terminal objective, then repeat under the mixed objective. Keep the reader, initialization, optimization steps and family sampling matched. Evaluate all decisions by exact DP for each complete episode. Track state counts, predictor calls and runtime, and include a compute-matched full-delay comparison.
4. Evaluate every checkpoint on the same held-out full-delay and longer-delay development families. Compare the diagnostics in Section B3, greedy retention and prediction error. Gains over both controls support a benefit from ordering. Gains only over full-delay training could come from exposure to the shorter examples. If retention rises while task success stays flat, examine utilization and decision value in C and F.

## 6. Experiment C — Predictor and memory coadaptation

**P1 — Test whether adapting the reader to the selector adds value.** Start from the same frozen backbone, shared adapter and initial selector in every arm. Keep a single frozen reference.

### C1. Investigate the training-distribution mismatch

A pretrained world model may encounter historical contexts during deployment that differ substantially from its training distribution.

Compare three conditions.

| Arm | Predictor | Adapter training contexts |
|---|---|---|
| C0 | Frozen shared adapter | No additional training |
| C1 | Updated adapter | Fixed behavior policies |
| C2 | Updated adapter | Current selector |

For the newly constructed short-context predictor, use the common initial adapter from Experiment A as the history-capable reference.

Match adapter architecture, training queries, observed targets and update count between C1 and C2. Hold the selector update budget fixed across all three arms. Evaluate the readers first with identical memory inputs, then with their own selectors. On recorded trajectories, C2 is on-policy for memory decisions only. Physical actions still come from the logged behavior policy.

### C2. Measure whether the predictor uses memory appropriately

Evaluate each predictor on the same set of contexts.

- Empty memory.
- Random memory.
- FIFO memory.
- Learned memory.
- Oracle informative memory.
- Incorrect but visually similar memory.

Define

$$
D_t=
L_t(M_{\mathrm{informative}})
-
L_t(M_{\mathrm{empty}}).
$$

Evaluate separately where the historical information is relevant and irrelevant to the forecast.

A well-adapted model should ideally exhibit

$$
D_t\approx0
$$

when historical evidence has little additional predictive value, and

$$
D_t<0
$$

when it resolves physical ambiguity.

### C3. Alternating optimization

Implement the following procedure.

~~~text
Initialize pretrained world model
Initialize memory adapter
Initialize memory selector

For each adaptation round.

    Freeze selector
    Collect selector-generated historical contexts

    Freeze pretrained backbone
    Update memory adapter using observed futures

    Freeze updated predictor
    Recompute memory action costs

    Update selector using downstream prediction risk

    Evaluate predictor and selector independently
    Evaluate complete system
~~~

Start with three adaptation rounds of ten selector epochs each.

Use the following comparison arms.

- Selector training alone.
- Predictor adaptation alone.
- Alternating optimization.
- Joint fine-tuning where computationally feasible.

Whenever the predictor changes, update the forecast tables or recompute the relevant cost estimates.

Measure whether C2 reduces the early prediction penalty relative to C1 without sacrificing final accuracy. If both improve equally over C0, the evidence favors additional adapter training and leaves the benefit of selector-specific contexts unresolved.

## 7. Experiment D — When should the model receive feedback?

**P2 — Follow-up on supervision.** The first paper uses the two prespecified objectives in B.

Separate **the objective weighting** from **the density of supervision**.

### D1. Query weighting

Investigate

$$
J=\mathbb E\left[\sum_t w_t L_t\right].
$$

Compare the following objectives.

| Objective | Query weighting |
|---|---|
| Terminal | All weight on the final query |
| Uniform | Equal weight at every query |
| Mixed | Half terminal, half earlier |
| Event-based | Weight on predefined physical decision events |
| Deployment-based | Weight according to actual prediction usage |

Do not assume that all future forecasts are equally important.

**Operational meaning of final.** Distinguish the query time from the time the forecast can be scored. For an episode with one deployment decision at clock \(q\), the final-only objective uses \(w_t=\mathbf 1[t=q]\). PushT sets \(q\) to the [last gap frame before the test push](../src/bounded_memory/environments/pusht/prepare_pusht_cog_marker_v5c_data.py#L172). For retained history \(M_q\), recent inputs \(R_q\), recorded commands \(a\) and observed features \(z\), its loss is

$$
L_q=\frac12\sum_{h\in\{6,12\}}
\frac{\lVert f_h(M_q,R_q,(a_q,\ldots,a_{q+11}))-z_{q+h}\rVert_2^2}{\dim z}.
$$

The selector acts before those targets are observed. The loss is fully measurable at \(q+12\). Exact DP assigns its expected cost through the selector's own later deletions to every prior decision, even when intermediate queries have zero weight. The resulting gradient can be small or zero. Both forecast heads in the [historical PushT world model](../src/bounded_memory/environments/pusht/train_pusht_cog_predictor.py#L95) receive the same twelve logged commands. A deployed system can condition forecasts only on action plans actually available at the query.

For a robot that replans repeatedly, log the clocks at which predictions actually inform a choice. A single restoration request supplies one such clock. Repeated requests define a deployment-weighted objective across clocks. An arbitrary video cutoff need not correspond to a decision. Evaluate downstream success separately. The [query-density study](../runs/roadmap_20261212/feedback.md) holds those weights fixed while varying the number of sampled losses.

**Counting example, with one-based clocks.** Suppose the historical budget is three and the recent window is two. At step 6 the recent frames are 5 and 6. Deleting one of frames 1–4 leaves four possible triples. A single deployed selector keeps one triple. The exact training table prices all four. The two horizons are outputs of a single forecast. This example changes the budget for illustration. The PushT runs use two old and four recent frames.

| Last usable query | Weighted clocks with mixed feedback | Distinct memory forecasts across those clocks | Forecasts needed for final-only loss |
|---|---|---:|---:|
| 20, with observations through 32 | 6–20 | 3,875 | 816 |
| 8, with observations ending at 20 | 6–8 | 34 | 20 |

At clock \(t\) the number of distinct feasible triples is \(\binom{t-2}{3}\). For instance 4, 10 and 20 triples occur at steps 6, 7 and 8. All paths that leave the same triple share its forecast. These counts describe the full memory graph across all first choices. Batched execution can score many memories in one call. Training reuses the [cached costs](../scripts/train_scorer/pusht_feedback.py#L77). In both objectives the [backward recursion](../scripts/train_scorer/optimization_pusht.py#L28) reaches the first deletion. The distinction is which clocks add a new prediction loss.

### D2. Feedback density

Under an identical expected objective, compare four sampling schemes.

- One sampled query per trajectory.
- Four sampled queries.
- Sixteen sampled queries.
- All eligible queries.

Use an unbiased estimator for $K$ query times sampled from a distribution $q$ that covers all positively weighted queries

$$
\widehat J_K=
\frac1K
\sum_{i=1}^{K}
\frac{w_{t_i}}{q(t_i)}
L_{t_i}.
$$

Maintain full sequential credit for every evaluated query.

Measure gradient variance, convergence speed, training compute and final performance.

This determines whether additional feedback improves learning independently of changing what the selector optimizes.

## 8. Experiment E — Physical intelligence benchmark

**P0 — Qualify the task alongside A and B.** Start with the decision-value test in F1. Before fitting a new selector for the physical task, establish that observable history improves decisions and that a simple controller or compact summary leaves room for better retention.

### E1. Task requirements

Every candidate task should contain the following properties.

| Requirement | Purpose |
|---|---|
| Hidden physical properties | Establish partial observability |
| Interaction-dependent evidence | Require physical inference |
| Multiple informative and uninformative events | Prevent trivial contact-based retention |
| Delayed consequences | Require long-term memory |
| Competing historical information | Establish a meaningful memory budget |
| Complementary observations | Require reasoning about relationships between frames |
| Action-dependent relevance | Connect memory to physical planning |
| Controllable simulator state | Enable counterfactual evaluation |
| Unseen physical configurations | Measure generalization |

### E2. First proposed task — Physical system identification

#### Start with the existing PushT v4 pilot

In [PushT v4](PUSHT_COG_CUE.md#L282), the object's response to a push provides evidence about its hidden center of gravity. There is no drawn marker. Reuse the existing simulator and probe design to test observability and decision value before adding new physics.

| Existing diagnostic | Result | What it establishes |
|---|---|---|
| Development simulator-state classifier | 40% from the present, 83% from first frame plus present | Physical history can help identify the hidden property with access to state |
| Validation I-JEPA features | 31% for a first-frame and query MLP, 28–38% across probe-frame tests, about 33% chance | These probes struggled to extract the property |
| Validation poses decoded from I-JEPA features using pose supervision | 59% from first frame plus present | A privileged diagnostic decoder recovered some information |

These tests differ in split, representation or supervision. Repeat on matched families with identical observation times, actions and probe capacity. Compare recent, full observable and simulator-state inputs. Exclude future outcomes from probe inputs. Weak visual probes alone cannot establish that the features contain no information. If only state inputs work, investigate the representation before tuning the selector.

#### Extend the physical task if needed

Keep hidden properties visually unmarked. Start with the existing center-of-gravity variation. Add a second property once the pilot establishes that the observation stream is informative and different physical actions are useful.

Vary the following properties independently where physically feasible.

- Mass distribution.
- Friction.
- Restitution.
- Moment of inertia.

Vary the timing and relevance of interactions so that recording every contact or a fixed frame index is insufficient.

#### Episode structure

**Phase 1 — Physical exploration**

The agent interacts with one or more objects through pushing, rotating or perturbing them.

The resulting motion contains information about their hidden physical properties.

Introduce multiple contacts with varying informativeness.

**Phase 2 — Memory management**

The agent performs additional interactions.

Historical evidence competes for a limited memory budget. The agent must decide which experiences are likely to remain useful.

**Phase 3 — Physical decision**

The agent receives a manipulation goal and must predict the consequences of candidate actions.

Candidate tasks include the following.

- Push an object into a target region.
- Rotate an object to a desired orientation.
- Move an object without tipping it.
- Select a suitable pushing trajectory under uncertain friction.

Vary whether the goal is known during exploration or revealed afterward.

### E3. Task qualification

Before fitting a learned selector on this task, run all controls on the same development families, goals, action sets and execution budgets. Compare every bounded method under a common persistent byte limit including metadata and recurrent state. Report inference cost separately.

| Control | Question |
|---|---|
| Recent-only predictor | Can the task be solved without history? |
| Full-history predictor | Does observable history contain useful information? |
| Causal bounded-memory oracle | Can an ideal streaming policy preserve useful evidence given what is known when it writes? |
| Hindsight bounded-memory oracle | How much does knowing the future goal at write time help? |
| FIFO, random, contact, fixed-time and coverage rules | Is a simple retention rule sufficient? |
| Compact recurrent model | Can a small learned state summarize all relevant evidence? |
| Streaming system identification | Can a running estimate of physical response from observations and actions suffice? |
| Strong reactive controller | Can immediate feedback eliminate the need for memory? |
| Privileged physical-state controller | How much performance is achievable with perfect system identification? |

For a late goal, replay each exploration prefix with multiple possible goals. The **causal oracle** chooses one sequence of irreversible writes shared by all those goals. It uses observable prefixes and bounded memory, maximizing expected success over the conditional distribution of future goals. The planner gets the goal at the decision. The **hindsight oracle** knows the goal before writing. Hold the reader, planner and budget fixed. Neither oracle can retrieve discarded frames. An oracle that sees hidden physics or future outcomes is a separate privileged diagnostic.

For small finite tasks, solve the causal problem over observable branches with a shared action for indistinguishable selector inputs. Enforce the same information constraints across families. If only an approximate policy is available, label it a causal reference and report its feasible performance without claiming optimality.

Use the following proposed development criteria after the F1 decision-value check.

- Full history improves task success over recent-only by at least 15 percentage points.
- Causal bounded memory recovers at least 70% of that improvement, measured relative to recent-only.
- The strongest simple alternative, including the reactive, recurrent and system-identification controls, remains at least 10 percentage points below the causal bounded reference.

**Dec 19 amendment for prospective experiments.** At Yixiang's request, any positive estimated development lead over the strongest simple alternative now suffices for the last criterion. The first two criteria still apply. Keep earlier decisions under the original screen in the record. Report the paired interval even when it crosses zero. Qualification authorizes training only. Evaluate learned competitors on fresh fixtures and measure costs when efficiency is in question. See the [locked FetchSlide design](../runs/fetch_learned_20261219/protocol.md).

If a compact summary solves the task, report that result and retain the task as a control. If only hindsight succeeds, examine the budget and goal uncertainty. If a strong recent controller suffices, redesign the physical decision. Set thresholds using development environments and freeze them before confirmation.

In the [gripper pilot](../runs/door_gripper_20261210/README.md), a feedback controller matched the full-history reader at 14 successes in 16 trials. In the [room study](../runs/room_feedback_20261211/README.md#L35), three float32 sums and three one-byte counts reproduced that reader's full-history predictions and success using 15 bytes. Both findings motivate screening these alternatives early.

### E4. Controlled difficulty variations

| Variable | Proposed values |
|---|---|
| Historical delay | 5, 10, 20, 40, 80 decisions |
| Historical memory budget | 1, 2, 4, 8 items |
| Number of objects | 1, 2, 4, 8 |
| Hidden physical properties | 1, 2, 3 |
| Distracting interactions | Low, medium, high |
| Goal availability | Before or after exploration |
| Physical generalization | Seen values, interpolation, extrapolation |

Avoid running the entire Cartesian product initially. Vary one dimension at a time around a fixed reference configuration.

## 9. Experiment F — Does better memory improve physical decisions?

Ultimately, the memory system should support physical control.

Prediction MSE may reward accurate predictions of visually dominant but decision-irrelevant information.

### F1. Construct counterfactual action outcomes

**P0 — Establish the value of information before training a memory model on a new physical task.** Different futures can still favor the same action.

Repeat these steps at each physical decision state.

1. Save the complete simulator state.
2. Generate a shared set of candidate actions.
3. Restore the simulator state before executing each candidate.
4. Record the resulting physical outcomes.
5. Evaluate the predicted outcomes under different retained memories.

Start with 16 candidate action sequences per decision.

Record the following outcomes.

- Task success.
- Final object position and orientation.
- Goal distance.
- Interaction effort.
- Constraint violations.

#### Does knowing the hidden physics change the best decision?

Let $C$ be the recent context, $h$ the full observable history including $C$, $s$ the physical state and $g$ the goal available at decision time. Use a common finite candidate set $\mathcal A(C,g)$. Let $U(s,a;g)$ be the probability of success after executing candidate $a$ from $s$ and following a fixed continuation controller. The controller receives the same observation channels in every comparison. Higher $U$ is better. In Section 1 the memory action values are costs, where lower is better.

The best recent-only value and the potential gain from exact physical state are

$$
V_C(C,g)=\max_{a\in\mathcal A(C,g)}
\mathbb E[U(s,a;g)\mid C,g],
$$

$$
\Delta_{\mathrm{info}}(C,g)=
\mathbb E\!\left[\max_{a\in\mathcal A(C,g)}U(s,a;g)\mid C,g\right]-V_C(C,g).
$$

The gain available from observable experience is

$$
\Delta_{\mathrm{hist}}(C,g)=
\mathbb E\!\left[
\max_{a\in\mathcal A(C,g)}
\mathbb E[U(s,a;g)\mid h,g]
\;\middle|\; C,g\right]-V_C(C,g).
$$

If $s$ suffices to determine the outcome distribution for each candidate and the same actions are available in every comparison, then

$$
0\leq\Delta_{\mathrm{hist}}(C,g)\leq\Delta_{\mathrm{info}}(C,g).
$$

The history-based planner can ignore extra observations. A state-informed planner can choose the best action for each state. A large state advantage can therefore coexist with useless history. To isolate one hidden property, vary only that property across matched states and hold the other physical variables fixed.

#### Estimation and decision rule

1. Create physical alternatives with common recent observations, recent actions and goal. Verify the match in the actual planner inputs. Use the target deployment probabilities over alternatives. Record how much of the task distribution the matched cases cover.
2. Replay the same candidate IDs from every saved state. Use paired randomness across candidates. With stochastic dynamics use independent repeats for action selection and scoring to limit bias from maximizing noisy estimates. Keep simulator state private to the evaluator.
3. On finite matched families, compare the mean of the statewise best returns with the best mean return using one action across the family. For history, group by observable information available at decision time. When exact grouping is infeasible, fit recent and history decision rules on independent families and report their held-out difference as a policy comparison. Do not pool visually distinguishable histories as identical or interpret fitted policy gaps as exact information values.
4. Report average gains in success percentage points, paired family intervals and the fraction of cases with a different optimal action. For ties, check whether a common optimal action remains. A change of preferred action with negligible regret provides little reason to invest in memory.
5. If the state gain is negligible, change the goal, physics or available actions. If only state access helps, improve the exploration or observation interface. Advance to E3 when both state and observable-history gains are practically meaningful. Use E3's proposed 15-point history gain as the development target and report uncertainty before committing to confirmation.

### F2. Compare supervision objectives

**P1 — Start with prediction MSE versus decision regret on a qualified task.** Freeze the same reader and planner. Compute each loss on the same retained memories, candidate actions and simulator outcomes. Change only the cost used for selector learning. Add ranking as a secondary comparison. Reserve direct interactive reward optimization for the online study in H.

#### Prediction-based supervision

For $K$ candidate actions, define

$$
L_{\mathrm{pred}}
=
\frac1K\sum_{i=1}^{K}
\|\hat y_i-y_i\|^2.
$$

#### Action-ranking supervision

Let $Q_i$ denote the measured return of candidate action $a_i$ corresponding to $U(s,a_i;g)$ in F1, and let $\hat Q_i$ be its estimate from the world model. Exclude tied pairs when evaluating ranking accuracy.

$$
L_{\mathrm{rank}}
=
\mathbb E_{i,j}
\log
\left(
1+
e^{-s_{ij}(\hat Q_i-\hat Q_j)}
\right),
$$

where

$$
s_{ij}=\operatorname{sign}(Q_i-Q_j).
$$

#### Decision-regret supervision

Define the action selected using memory $M$ as

$$
\hat a(M)=\arg\max_a\hat Q(M,a).
$$

Then

$$
L_{\mathrm{regret}}(M)
=
\max_a Q(a)-Q(\hat a(M)).
$$

Use a fixed tie-breaking rule for the planner. With discrete retention, tabulate this loss for each feasible memory and differentiate its expectation over selector decisions. This requires no gradient through the planner's argmax. Keep outcomes used for final scoring independent of training.

#### Direct task-success supervision

For an interactive environment,

$$
J_{\mathrm{task}}(\theta,\psi)
=
\mathbb E_{\tau\sim\pi_{\theta,\psi}}
\left[
\sum_t\gamma^t r_t
\right].
$$

Here $\tau$ denotes the physical trajectory, $r_t$ the task reward and $\gamma$ the discount factor. Maximize expected return.

Compare these objectives using identical memory architectures, predictor capacity, candidate actions and planning budgets.

### F3. Evaluation

The **primary endpoint should be physical task success on unseen configurations**.

Track the following secondary endpoints.

- Decision regret.
- Action-ranking accuracy.
- Prediction MSE.
- Interaction count.
- Energy consumption.
- Memory usage.
- Inference latency.
- Robustness to longer historical delays.

Proceed from identical-state counterfactual comparisons to independent closed-loop simulator rollouts.

This progression separates memory-induced decision quality from the additional effects of changing physical trajectory distributions.

## 10. Experiment G — Memory representation and scalability

**P2 — Extend the representation study.** The compact recurrent and streaming identification controls already run in E3.

Discrete frame retention provides an interpretable starting point and permits exact DP at small budgets.

The general framework should also accommodate latent memory.

### G1. Compare memory representations

| Representation | Update mechanism |
|---|---|
| Raw frames | Discrete eviction |
| Encoded frame tokens | Discrete eviction |
| Observation–action chunks | Chunk selection |
| Compressed historical tokens | Learned aggregation |
| Recurrent latent state | Continuous state update |
| Hybrid memory | Explicit evidence plus latent summaries |

Match the following resources across methods.

- Persistent memory bytes.
- Predictor input tokens.
- Inference computation.
- Access frequency.

Include compact recurrent controllers and learned system-identification representations as strong baselines.

Physical properties may be sufficiently low-dimensional that a recurrent latent state can outperform explicit frame retention.

### G2. Scalable credit estimation

Use exact DP as a diagnostic reference where feasible.

**Dec 19 evidence.** On modified FetchSlide, the [matched neural comparison](../runs/fetch_learned_20261219/README.md) favored full-history imitation over neural regret training. On separate setups the [fitted cost comparison](../runs/fetch_critic_20261219/README.md) found a 23.39-point gain from accounting for later evictions in the same value estimator. It also led the strongest neural selector by 12.23 points. A task-specific peak rule beat it by 2.39 points. These are single physical commitments with two sensor tokens, a frozen empirical world model and all candidate outcomes available during offline training. Larger budgets, pretrained visual models and repeated robot decisions remain open.

Compare four approaches.

- Exact expected action costs.
- Sampled future rollouts.
- Learned cost critics.
- Energy-based policy improvement.

Measure relative action-cost accuracy using

$$
\epsilon_{\mathrm{rel}}
=
\mathbb E
\left|
(\hat Q_i-\hat Q_j)
-
(Q_i-Q_j)
\right|.
$$

Also evaluate action-ranking accuracy, survival probability, prediction risk and task performance.

For latent memory, exact DP generally becomes impractical because continuous memory states do not naturally recombine. Use differentiable unrolling or approximate policy evaluation as appropriate.

## 11. Experiment H — Online memory learning

**P2 — Extend the study to parameter updates during deployment.** The first paper tests streaming memory decisions with fixed deployment parameters.

Once the offline memory system works, investigate whether it can improve through downstream interaction.

Introduce distribution shifts in object properties, environment layouts or task requirements.

Evaluate four conditions.

| | Frozen predictor | Adaptive predictor |
|---|---|---|
| Frozen selector | Offline reference | Predictor adaptation |
| Adaptive selector | Memory adaptation | Joint adaptation |

Include an offline reference with equivalent optimization compute.

### Online protocol

1. Initialize all methods from matched pretrained checkpoints.
2. Generate an independent physical deployment sequence.
3. Allow memory updates during each episode.
4. Record predictions before observing their outcomes.
5. Update model parameters using subsequently observed outcomes.
6. Evaluate performance throughout deployment.
7. Introduce previously unseen physical regimes.
8. Measure recovery speed and retained performance.

Initially freeze persistent model parameters within episodes. This prevents model weights from becoming an unaccounted source of episodic memory.

Maintain a separate bounded training replay buffer that the planner cannot directly access.

### Evaluation

Measure the following outcomes.

- Initial downstream performance.
- Improvement per interaction.
- Adaptation speed.
- Cumulative task reward.
- Performance immediately after environmental shifts.
- Recovery speed.
- Catastrophic forgetting.
- Additional computational cost.

## 12. Experimental standards

Apply these requirements throughout the project.

### Fair comparisons

Base claims of better selection on **direct comparisons against trained retention policies**. A policy counts as learned when its memory decisions are fitted from data. A learned predictor coupled to a fixed retention rule is a diagnostic control. Keep these controls for physical task qualification, failure analysis and estimating headroom. Exclude them from counts of learned competitors.

Use two complementary comparisons. First isolate the learning rule with the same selector architecture, initialization, reader, causal inputs, memory budget, data order, optimization steps and evaluation. Compare observed-outcome supervision to full-history forecast imitation, then compare exact and sampled policy gradients on the same outcome. Second, test competing trained methods with the same deployment resources. Declare method-specific training costs and privileged inputs. Compare each policy to every eligible learned baseline on paired examples. Report physical success separately from forecast error. See the [household protocol](../runs/room_learned_comparison_20261212/protocol.md) and [PushT protocol](../runs/pusht_learned_comparison_20261212/protocol.md).

Distinguish four types of reference by the information available when writing memory.

| Reference | Allowed information | Interpretation |
|---|---|---|
| Generic rule | Observed stream and clock, e.g. FIFO or random reservoir | Low-prior control |
| Domain-engineered rule | Observable poses, known probe schedule or response statistics | Deployable when its assumptions hold. Declare the assumptions and count persistent state. |
| Pretrained multimodal selector | Same causal observations and task information as the tested selector | Strong prior. Measure zero-shot performance before adaptation. |
| Privileged reference | Hidden instance parameters, annotated cue locations unavailable to the agent, or future outcomes | Diagnostic reference. Specify whether it is actually optimal within a stated class. |

Run the frontier VLM first as a standalone selector. At overflow show the two slots, incoming item, recent observations, permitted actions and currently revealed goal. Freeze the prompt before confirmation. Require one legal deletion, no conversation history and no external replay. Reset any other persistent state or charge it to the budget. Score the same frozen reader on the resulting histories. Match observation modality when attributing effects to selection, and label any RGB-versus-embedding comparison as a system comparison. Count calls, input tokens, latency, and marginal cost. Keep goals hidden until the designated reveal clock. Report advance-goal access separately. A VLM warm start is a separate intervention.

Test generalization by freezing each rule, selector, prompt and reader before shifting the interaction schedule, object or dynamics. Report within-distribution results, zero-shot transfer and matched adaptation separately. A deployable handcrafted method remains a competitor whenever it can use the same observations. Its performance quantifies the gain available from prior knowledge.

- Match pretrained backbone, data, memory budget and planning budget for comparisons that isolate retention. Label full-history and privileged references separately.
- Separate reader initialization from selector initialization.
- Report pretraining and downstream adaptation costs independently.
- Report predictor calls, selector updates, simulator interactions, persistent bytes and runtime. Include compute-matched controls and count any teacher pretraining or cost-table generation.
- Distinguish stochastic training performance from greedy deployment performance.

### Information boundaries

- No future observations in selector inputs.
- No simulator state or privileged physical parameters in deployable methods.
- No oracle cue annotations in the proposed annotation-free method.
- Audit preprocessing, sampling, initialization and checkpoint selection with privileged metadata removed. Keep diagnostic artifacts separate from deployable checkpoints.
- No uncounted historical access through auxiliary networks, caches or recurrent variables.
- During imagined rollouts, never introduce future ground-truth observations. Explicitly distinguish real historical evidence from model-generated context.

### Scientific reproducibility

- Preserve existing experimental results.
- Use development environments for task design and hyperparameter selection.
- Reserve fresh confirmation environments for final evaluation.
- Report individual reader and selector seeds and paired 95% intervals. Resample independent physical families while keeping siblings, goals, variants and method pairs together. State when intervals condition on the tested seeds.
- Record unsuccessful and inconclusive experiments.
- Specify in advance what evidence would contradict each hypothesis.

### Before confirmation

Freeze the task generator, family splits, observation channels, preprocessing, candidate actions, budget accounting, seeds, comparison arms, training schedules, deployment rule and checkpoint selection. Record benchmark thresholds, minimum meaningful effects, uncertainty calculations and failure criteria. Choose the primary comparison on development data and keep confirmation families untouched until the protocol is fixed.

For the main physical comparison, use paired task success on unseen families against the strongest eligible budget-matched learned baseline chosen on development data. Always include recent-only and A-empty. Record both selection gains with a shared reader and end-to-end gains after adaptation. Report inconclusive intervals as such.

### Engineering

- Use the existing public research branch as the implementation reference.
- Keep the architecture modular across selectors, predictors and environments.
- Run experiments through Torch compute allocations.
- Edit code locally and synchronize through Mutagen.
- Maintain machine-readable configurations, checkpoints, evaluation outputs and human-readable reports.

## 13. Execution order

### First paper

Start all three P0 workstreams in parallel. Use existing Motion and PushT data for mechanism studies while qualifying a physical task separately.

| Priority | Workstream | Main deliverable |
|---|---|---|
| **P0** | A — Annotation-free acquisition | Rebuild neutral inputs. Compare recent-only, A-empty, random, FIFO and learned retention with content checks. |
| **P0** | B — Long-horizon optimization | Prioritize B2a and B2b. Compare RL with continued supervision and cross the same starting selectors with both feedback schedules. Run B5b in parallel. Separate occupancy, action probability and cost differences. Test warm starts, temperature and delay curriculum. |
| **P0** | E + F1 — Physical qualification | Screen PushT v4 for decision value, observability, causal feasibility and strong simple alternatives. |
| **P1** | C — Reader adaptation | Test whether training on selector-generated memories adds value over equally trained fixed-policy contexts. |
| **P1** | F2–F3 — Decision quality | Compare forecast and regret supervision, then measure closed-loop success on unseen physical families. |
| **P1** | A — Independent confirmation | Repeat the core controls with an independently pretrained short-context world model. |

### Decisions after exploration

- If A-empty matches the history arms and content swaps do little, investigate the representation and reader before attributing gains to memory.
- If history helps but learned retention fails to beat simple alternatives, report the history benefit separately. Use B to determine whether optimization or the lack of a selection advantage explains the result.
- If E and F1 fail, preserve the task as a negative control. Revise the physical scenario on development data before investing in large selector runs.
- If C adds no measurable benefit, retain the simpler frozen reader. If F shows lower forecast error without higher task success, limit the claim to prediction.

### Follow-up studies

**P2** covers D (query weighting and feedback density), G (broader representations and scalable credit estimation) and H (online parameter adaptation). These studies are independent extensions of the first paper.

## 14. Intended research contributions

The eventual paper should be structured around three principal contributions.

### Contribution 1 — A unified formulation of context retention

Formalize bounded context management for pretrained world models as a sequential decision-making problem encompassing discrete retention, latent compression and predictor adaptation.

### Contribution 2 — A method for acquiring long-term memory

Develop a lightweight mechanism that augments pretrained short-context world models with learned memory management and history integration, addressing long-horizon credit assignment and predictor–selector mismatch.

### Contribution 3 — Physical intelligence through experience retention

Demonstrate whether retaining and exploiting evidence of hidden physical properties improves prediction, planning and task success under bounded computational resources.

Treat weak long-horizon credit as a testable explanation. The existing survival intervention motivates the hypothesis. Evidence for the mechanism requires measuring the gradient factors during learning and checking whether a targeted intervention improves both retention and the relevant downstream outcome.

**The ultimate success criterion is that we can take a pretrained world model with limited temporal context, equip it with our method, and demonstrate that it becomes more capable of interacting with partially observable physical environments through learned memory management.**
