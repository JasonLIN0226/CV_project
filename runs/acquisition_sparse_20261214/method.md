# Learning which experiences to keep by sampling memory decisions

**Proposed core comparison within [B and G2](../../docs/context-retention-for-pretrained-world-models.md#g2-scalable-credit-estimation).** Use sparse policy gradients as the general implementation and exact DP as a reference on small problems. The [matched PushT study](../acquisition_mixed_start_20261213/README.md) found no clear forecast advantage for exact training. That result leaves computational efficiency unresolved because both methods still constructed every pair cost. The [sparse experiment](protocol.md) changes how visited states are evaluated. It uses the existing PushT data in parallel with [physical qualification](../roadmap_20261212/physical-qualification-20261214.md). This leaves the physical criteria, confirmation allocation and later online-adaptation study in place. No additional exhaustive sweep takes priority over these controls.

## Objective and gradient

Let an offline record $x$ contain observations, recorded physical actions and later targets. Let $m_{t-1}$ denote persistent memory. A selector sees causal information $s_t$, including the eligible incoming item, and samples an admissible deletion $d_t$ with probabilities $\pi_\theta(\cdot\mid s_t)$. The surviving memory is $m_t=f(m_{t-1},x_{\le t},d_t)$. The world model parameters $\phi$ remain frozen. At query $t$ the world model can condition on a recorded action plan $u_{t:t+h-1}$ that the selector cannot inspect. It incurs a cost

$$
c_t=w_t\,\ell\!\left(W_\phi(m_t,x_{\le t},u_{t:t+h-1}),y_{t+h}\right),
\qquad
J(\theta)=\mathbb E_{x\sim D}\mathbb E_{d\sim\pi_\theta(\cdot\mid x)}
\left[\sum_{t=1}^{T_x} c_t\right].
$$

Here $w_t$ is a fixed query weight and $w_t=0$ for an unscored time. The data distribution $D$ stays fixed. Only memory trajectories follow the current policy. This objective measures prediction along recorded physical actions. It cannot identify the consequences of substituting a different physical action without additional information.

Assume a finite horizon, fixed feasible action support given the history, differentiable positive probabilities on that support, integrable score–cost products, and no direct dependence of costs, observations, or memory transitions on $\theta$ when the discrete decisions are fixed. For finite records, differentiate the finite sum over paths. Applying the log derivative to the product of action probabilities gives a score at each decision times the total cost. Conditional on the record and past decisions, that score has expectation zero. Earlier costs are fixed under that conditioning, so they cancel. The remaining terms give

$$
\nabla J=\mathbb E\sum_t
\nabla_\theta\log\pi_\theta(d_t\mid s_t)\,[G_t-b_t],
\qquad G_t=\sum_{k=t}^{T_x}c_k.
$$

The baseline must have zero expected product with the score. A sufficient condition is independence of the current action conditional on the record and preceding memory decisions. With $K\ge 2$ conditionally independent paths per record, take $b_t^{(i)}=(K-1)^{-1}\sum_{j\ne i}G_t^{(j)}$. Compute the cost-minimization gradient by differentiating the log probabilities only. The estimate is unbiased before clipping and optimizer transformations. It need not have low variance. If a learned continuous write or the world model also depends directly on $\theta$, the omitted derivative must be restored.

## What scales

For $T$ decisions and a fixed memory budget $B$, direct sampling visits $KT$ post-decision memories. A full table of all budget-sized subsets at all query clocks has

$$
\sum_{t=1}^{T}\binom{B+t}{B}=\binom{B+T+1}{B+1}-1
$$

entries when memory starts full and one item arrives per clock. This counts forecasts, not policy FLOPs. Direct sampling still scores up to $B+1$ candidate drops at each visited state. Exact duplicate forecasts can be shared without removing any path's gradient. Sorting or grouping these duplicates adds implementation costs. For $E$ epochs, compare $EKT$ against one reusable table if the world model and records are fixed. A linear per-epoch method can spend more in total at short horizons. Streaming deployment stores only the retained items, while this training implementation stores the sampled trajectory and its gradient graph. Its working memory grows with horizon.

## What the evidence would support

- The random-start arm tests whether selector training can run without a dense bootstrap. The supervised-start arm isolates the impact of sparse continuation after the same dense initialization.
- Matching the table estimator on small trees tests the gradient. Paired forecast comparisons on logged episodes test optimization. Runtime and memory need separate measurements. Repeated tensors test implementation scaling only.
- If an item faces 100 conditional survival probabilities all equal to 0.95 given survival so far, its probability of lasting is $0.95^{100}\approx0.00592$. Even 16 independent paths give only about a 9.1% chance that at least one retains it. This illustration assumes fixed conditional probabilities. Empirical survival and causal usefulness need to be measured separately.
- **Claim supported by construction.** The selector can learn from observed outcomes without a full-prefix imitation target and without enumerating retained sets. Whether a frozen short-context pretrained world model uses the selected information well, whether survival remains adequate on genuinely longer tasks and whether physical decisions improve are separate empirical claims. The PushT world model used here has already been trained to consume histories.
