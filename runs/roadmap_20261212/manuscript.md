# When does a world model need to keep a particular observation?

*Research draft · [Experiment design](../../docs/context-retention-for-pretrained-world-models.md) · [Results and scope](README.md) · [Reproduction guide](reproduction.md)*

## Abstract

A world model with a bounded context must decide which observations to retain before it knows which predictions will depend on them. We separate three questions. Can the model use the content of two old observations? Does the training signal give useful credit for decisions that leave an observation vulnerable to later deletion? Does the resulting memory improve actions? On a marked pushing task, replacing the two retained observations with matched alternatives degraded final forecasts and left an earlier forecast nearly unchanged. Optimizing exact expected prediction cost through future deletions preserved final accuracy better than continued supervised training in a mixed-feedback setting. In a separate experiment without cue labels, recent-only prediction outperformed the selected system when each forecast counted equally. We found no clear gain from exact integration over computing policy gradients with 16 sampled paths from the same initialization. Robot simulations exposed an additional constraint. Compact summaries could preserve most relevant information in several physical tasks. The evidence supports query-specific forecast benefits and distinguishes them from control improvements.

## 1. A prediction has a user and a clock

A robot about to push an object may need to remember a property revealed during exploration. Its last four images may contain no trace of that property. Retaining the revealing view occupies space that could help with other forecasts. The utility of a write depends on which queries will actually be issued, how later writes will affect the surviving evidence and what the world model can decode.

Let a stream supply eligible historical items in chronological order. The recent window has four frames. A separate memory holds two expired items. At overflow the selector deletes one of three candidates. Write $s_t$ for the pair before deletion, $d$ for the deletion and $F_t(s_t,d)$ for the surviving pair. A policy $π_θ$ uses only the accessible stream and its two slots. On a fixed recorded trajectory, $c_t(s)$ is the world model's forecast loss with resulting memory $s$. For nonnegative query weights summing to one the objective is

$$
J(θ)=E_{trajectory} E_{π_θ} \sum_t w_t c_t(F_t(s_t,d_t)).
$$

A terminal-only objective sets one weight to one. In [PushT](../../src/bounded_memory/environments/pusht/prepare_pusht_cog_marker_v5c_data.py#L172) this is the last gap frame before a test push. The forecast is scored later, at offsets six and twelve. A mixed objective assigns half the weight to this query and half uniformly to earlier prediction opportunities. A deployment with repeated planning requests instead induces a distribution over the clocks of those requests. Evaluating a forecast against later observations is distinct from measuring whether a selected action succeeds.

## 2. What changes when a policy learns from its own later choices?

For a fixed trajectory the following recursion prices each feasible drop with the same world model and the same command sequence.

$$
Q_t(s,d)=w_t c_t(F_t(s,d))+V_{t+1}(F_t(s,d)),\qquad
V_t(s)=\sum_d π_θ(d\mid s,t) Q_t(s,d),\qquad V_{T+1}=0.
$$

When the policy has no additional persistent state, different deletion sequences that leave the same pair have identical continuations. With $n$ previous candidates there are at most $n(n-1)/2$ pair states. Exact dynamic programming (DP) combines all incoming probability mass at each pair. It integrates the stochastic policy on the recorded trajectory. Environment actions remain logged and the deployed selector is greedy. Exact integration of deletion noise supplies neither counterfactual environment trajectories nor a guarantee of finding the best policy.

For independent softmax logits $u_t(s,d)$ at temperature $τ$ and state occupancy $ρ_t(s)$, a local derivative is

$$
\frac{∂J_{trajectory}}{∂u_t(s,d)}
=\frac{ρ_t(s)π_θ(d\mid s,t)}{τ}
\left[Q_t(s,d)-V_t(s)\right].
$$

Parameter gradients sum those contributions through the shared network. A future loss participates in every earlier reachable choice, but a zero or tiny cost difference gives little credit. Suppose a view would help at the final query if it survived. If later decisions nearly always evict it, the final forecast can be almost invariant to whether it was admitted. Under uniform deletion its probability of surviving forty more decisions is $(2/3)^{40}$, about $9×10^{-8}$.

The [supervised control](../optimization_continue_20261212/protocol.md) evaluates all candidate deletions while keeping the survivors fixed in later forecasts. It trains on soft deletion probabilities. Exact DP uses the current policy to price later choices and weights states by current reach. Both are trained offline. Their comparison changes several factors together. The separate [one-round experiment](../optimization_pusht_20261212/objectives_all.md) holds incoming states fixed to distinguish the effects of the loss and continuation rule. [Full-history imitation](../acquisition_imitation_20261212_matched/results.md) supplies another supervision target. [SPACE](../space_pusht_20261212/README.md) also prices whole memories using outcomes and uses a training bank for retrieval. Our exact calculation concerns subsequent actions of the trained policy under a two-slot budget.

## 3. Can the world model use the selected evidence?

The [acquisition study](acquisition.md) couples a frozen short-context model to a memory adapter. A0 is the original model. A-empty controls for extra training and capacity without historical content. A6 trains its adapter with access to the full eligible archive. We freeze that model, train a selector on two-slot forecasts and deploy it with two slots. The adapter's training budget exceeds its deployment budget. These runs remove annotated cue selection and privileged preprocessing. The task still visibly marks the latent property.

![Content contrasts](figures/content.png)

On [distractor PushT development families](../acquisition_content_dev_20261212/development.md), standardized MSE averaged over both forecast horizons was 0.4963 with the retained pair, 0.5615 for A0 and 0.5634 for A-empty. With selected times held fixed, replacing content with each of the two other physical siblings increased error by 0.2808 [0.2364, 0.3280]. The siblings had identical recent observations and action plans. At an earlier query this replacement produced a difference near zero. The two-slot system was then **worse** than A0 by 0.0733 [0.0588, 0.0888]. These results are consistent with useful late evidence and a separate early cost from changing the world model's input distribution. They cannot isolate the cause of that early cost.

Against a matched learned imitation selector, the late difference was −0.0061 [−0.0197, 0.0073]. This leaves the supervision advantage unresolved. In [Motion](../acquisition_motion_20261212/README.md), a feature advantage against FIFO coexisted with worse decoded position error. In an [independently pretrained model](../independent_lewm_20261212/acquisition.md), the learned arm improved over the original model but its contrast with A-empty included zero. The native sampling cadence also omitted the informative frame in 14 of 32 families. [Alternating adaptation](../acquisition_pusht_20261212/round_results.md) did not improve final prediction over equally trained fixed contexts. We therefore isolate selection with a frozen world model.

## 4. The effect of RL depends on which queries count

The [historical crossover](../optimization_crossover_20261212/cross_both_omit.md) uses a separate world model with privileged training information. From each of two supervised starts we continue cross-entropy (CE) or optimize expected forecast loss with DP under both weighting schemes. The contrasts match additional selector linear multiply-accumulates. They allow different numbers of parameter updates, optimizer overhead and runtime. A separate copy of the start is left unchanged. The primary analysis excludes one distractor seed pair whose original supervised training data could not be reconstructed exactly. A [rebuilt-start sensitivity analysis](../optimization_crossover_20261212/cross_both.md) gives the same qualitative conclusion.

![Within-start feedback contrasts](figures/training.png)

The largest final accuracy gap came from the stronger final-only starting policy. With mixed training and distractors, late MSE was 0.3829 at initialization, 0.4594 after CE and 0.3882 after DP. DP's late advantage over CE was 0.0713 [0.0535, 0.0906], while its advantage over the unchanged start was −0.0052 [−0.0147, 0.0042]. DP mostly preserved existing late performance. CE performed better at earlier queries by 0.0512 [0.0374, 0.0666]. Combining both windows, DP improved over CE by 0.0101 [0.0020, 0.0180] and over initialization by 0.0217 [0.0139, 0.0297]. The analogous clean combined advantage over CE was inconclusive. Final-only training gave no consistent advantage to switching to DP.

A [counterfactual intervention](../optimization_pusht_20261212/survival_development.md) held the incoming pool fixed and forced the last informative display to survive later decisions. With distractors the mixed benefit of admitting the display changed from −0.0018 [−0.0023, −0.0014] to +0.0440 [0.0191, 0.0676]. The reversal establishes a dependence on future survival for that fitted policy. Protection requires a privileged annotation. It cannot establish why the optimizer reached that policy.

[Neutral initialization results](../acquisition_warm_20261212/results.md) show that warm DP improved over its own supervised start with distractors by 0.0232 [0.0072, 0.0403]. The clean interval included zero. The supervised start incurs additional training cost. The [neutral crossover](../acquisition_crossover_20261212/protocol.md) is the matched test of changing training rules.

### Matching the supervision, the estimator and the evaluation times

On the [frozen A6 world model](../acquisition_learned_20261213/verified.md) we compared policies trained on observed futures to policies trained on the full-prefix forecast. Both minimized the corresponding squared error through exact DP. On clean PushT, from a random start, the observed target increased mixed error by 0.03561 [0.02150, 0.04918]. From a shared final-supervised start it reduced mixed error by 0.01378 [0.00454, 0.02301]. Earlier forecasts improved enough to offset worse final forecasts. Both warm policies had already seen observed-outcome supervision. Only the random start tests the target throughout training. None of the three distractor target comparisons established an advantage.

The [matched gradient experiment](../acquisition_mixed_start_20261213/README.md) held the observed target and starting checkpoint fixed. Both procedures credited each deletion with later costs under the current policy. REINFORCE used 16 sampled paths per history and a leave-one-out baseline. Both implementations scored all candidate sets. On clean PushT the exploratory mixed-supervised policy had lower mixed error than 16 of 17 trained control configurations. The remaining comparison, exact minus sampled gradients from that same start, was +0.00043 [−0.00447, 0.00517]. With distractors it was −0.00098 [−0.00911, 0.00669]. Exact integration removes sampling over deletion paths. Its effect on deployed accuracy remains inconclusive.

![How query weights change the forecast advantage of the fixed A6 selector](../acquisition_clock_controls_20261213/weights.png)

We also [rescored the reference](../acquisition_clock_controls_20261213/README.md), final supervision followed by mixed DP, against the original four-frame world model on exactly the same query schedule. On distractors the mean earlier cost increased by 0.07223 while the final cost decreased by 0.08177. Giving half the weight to the final query yielded a difference of −0.00477 [−0.01702, +0.00810]. Equal weight per forecast within each trajectory yielded +0.06899 [+0.05752, +0.08225]. This post hoc reweighting keeps predictions fixed. The decision problem must determine which forecasts matter.

## 5. Physics, compact state and real decisions

Across the [three unmarked physical designs](physical.md) hidden state changed the optimal push, and full history improved fitted open-loop policies. Still, all three missed a prespecified qualification criterion. For example, with three interaction probes a 64-byte response estimate scored 83.16% against a factual ceiling of 86.67%. A ten-point lead over that estimate is impossible on these sampled open-loop continuations. This bound depends on the particular action menu and trajectories. It does not bound a new closed-loop controller. We withhold a claim of physical superiority.

[Further screens](roadmap-status.md) covering relative rotation, friction and restitution also failed to qualify. With [eight objects](../physical_packing_20261213/README.md) and a 64-byte peak budget, an engineered summary that kept eight-bit statistics during exploration and compressed each finished record to three bits per statistic gained 24.13 success points [20.35, 27.92] over rounding to three bits at every update. Both ended with six bytes per object. Peak working storage differed. The four independent groups support a diagnostic comparison only.

A separate [household comparison](representation_results.md) tested six systems with 256 bytes of historical state. A recurrent update improved cabinet restoration by 3.24 points [1.06, 5.32] over learned discrete eviction. A task-specific 15-byte map reproduced the full-history predictor. [Increasing query density](../room_feedback_density_20261212/summary.md) removed a source of gradient variance without a clear improvement in restoration. [Four sampled continuations](../room_credit_estimators_20261212/summary.md) ranked deletion costs more accurately than the learned critic but required more pool evaluations than exact DP here. A [small local vision-language selector](vlm/README.md) frequently behaved like FIFO.

![Offline and online adaptation](figures/deployment.png)

During [360 live simulator visits](online.md), joint online adaptation gave an inconclusive gain of 7.50 points [−3.61, 19.44] against matched offline training in shifted kitchens. Selector-only adaptation gained 7.78 points [0.28, 17.78] there relative to matched offline updates, but lost 6.76 points [3.80, 9.26] overall relative to frozen deployment. Performance had already declined during initial visits before the shift. The evidence does not isolate catastrophic forgetting.

## 6. Interpretation and uncertainty

The experiments distinguish content use, choice of training rule and downstream utility. A system may use memory effectively even when another trained policy performs just as well. A large final-query gain relative to one continuation may reflect preservation of the starting solution. A physical task may require history yet admit a compact engineered summary. Each claim needs its own control.

Development intervals resample 32 PushT families or five kitchens with related outcomes kept together. Smaller station groups are reported separately. Seeds are fixed repeated fits. Intervals do not account for method selection or repeated use of development data. The [repeatability check](../optimization_crossover_20261212/repeatability.md) also shows sensitivity across runs. No external model or raw dataset is redistributed. [Execution and audit appendix](reproduction.md).
