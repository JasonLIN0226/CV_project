# Learning the value of the surviving records

Let a recorded episode contain an ordered stream of eligible observations. At decision \(t\), the current pool \(P_t\) holds the \(B\) archived records and the next arrival. Deleting \(a\) leaves \(M_t=P_t\setminus\{a\}\). The cost \(c_t\) is the weighted error of the frozen world model or the failure of its planner’s chosen action. It is zero at unscored times. In modified FetchSlide only the last of 14 decisions incurs a cost. Every sampled memory path chooses its own terminal load.

## What the critic estimates

Write \(G_t=\sum_{u\ge t} c_u\). A critic estimates the expected remaining cost after a candidate deletion. A useful eviction policy needs good **relative** action costs. A small average regression error can still reverse the best deletion. Distinct histories may share the same representation. In that case, a conditional value depends on the distribution of histories reaching the representation, and bootstrapped targets can be biased.

### Neural actor and critic

For each candidate survivor set the actor and critic independently compute the first and second moments of their item embeddings, concatenate a clock encoding and predict a logit or cost respectively. The networks can score all deletions by subtracting each item's contribution from the pooled sums. No additional state persists between writes. In the FetchSlide adapter the age is implicit in the public clock and the record's address. The original actor also used a separate age feature. These are system comparisons, with different architectures, costs and numbers of parameters.

For **ac**, half of the paths explore by reservoir sampling, while the remaining half draw actions from the current policy. At a sampled transition, fit the critic using the detached target

\[
y_t=c_t+\sum_b \pi_\theta(b\mid P_{t+1})Q_\phi(P_{t+1},b).
\]

The second term vanishes at the terminal query. The policy update at each visited pool targets

\[
p^+ = \arg\min_p\{\langle p,Q_\phi\rangle+
\tau D_{\rm KL}(p\Vert\pi_\theta)+\tau D_{\rm KL}(p\Vert u)\},
\qquad p^+(a)\propto \pi_\theta(a)^{1/2}\exp(-Q_\phi(a)/(2\tau)),
\]

where \(u\) is uniform on legal actions. A cross-entropy step fits the actor to this target. The closed form follows by differentiating on the simplex with a multiplier for normalization. The target is the exact optimizer for the supplied cost vector. Approximation of the cost, projection into network parameters and greedy deployment can all change the outcome. **fqi** uses the minimum successor estimate in the backup and deploys the critic directly.

### Corrected policy gradient

For **corrected**, sample every action on-policy. With the critic fixed before drawing the batch, let \(b_t\) be the mean of the other paths' returns for this episode. The contribution to the cost gradient is

\[
(G_t-b_t-Q_\phi(P_t,a_t))\nabla_\theta\log\pi_\theta(a_t\mid P_t)
+\sum_a Q_\phi(P_t,a)\nabla_\theta\pi_\theta(a\mid P_t).
\]

Condition on the episode, prefix, previous training batches and other paths. The expected subtracted action-dependent term cancels the sum since \(\pi\nabla\log\pi=\nabla\pi\) at positive probabilities. The score has mean zero, so the independent baseline contributes zero. Under the sampled gradient assumptions in the paper, summing over decisions estimates the same expected gradient before clipping even when the critic is inaccurate. The variance may increase. Regress the critic separately on observed returns. Deployment uses the actor alone.

## Backward regression and actor projection

For the [backward method](backward/protocol.md), generate a fixed number of reservoir and policy paths. Write \(z_i\) for a bounded embedding with an intercept, optionally extended with fixed random cosine features. The feature of a chronological survivor set is

\[
 \Phi(S)=\binom B2^{-1}\sum_{i<j,\ i,j\in S} z_i z_j^\top.
\]

For one slot use the self-product. No embedding is trained on the held-out outcomes. At the last decision, fit a ridge regression of the cost on the sampled feature matrices. At every prior decision fit a new matrix \(W_t\) using the target above, with the locally improved next policy and the next fitted critic. The next arrival is used in the training target only. For each visited pool, evaluate all legal next actions through inner products with the critic. Only the sampled memory incurs a world-model query. There is no hindsight choice among terminal labels.

The actor and critic have different roles. The critic is fitted separately at each time in reverse order. The actor represents the deployment logit coefficients by a linear combination of at most eight cosine functions of the public clock. With old actor coefficients \(A_t\), the pointwise policy target has logit coefficients \((A_t-W_t/\tau)/2\), up to a constant across actions. Project these coefficient matrices by least squares onto the time basis before collecting new paths. This projection need not minimize policy KL. The first pass samples only reservoir paths. Each later pass splits equally between reservoir and actor paths.

At fixed sample count, representation dimension, slot budget, passes and paths, regression work and the number of sampled decisions grow at most linearly with horizon. There is a dense linear solve in the feature dimension at each step. These counts exclude sorting and deduplication. Actor size stays fixed as the number of reachable memories and the horizon increase. Training collects all sampled paths in a pass before the reverse sweep, which can require significant RAM. The [longer cued turns](paths/gate-both.md) extend the clock basis from 23 training decisions to 39 decisions at evaluation.

### Kernel actor on the paper tasks

The [primary configuration](transfer/protocol.md) uses 256 incoming training landmarks, 24 bounded Gaussian kernel coordinates and a constant. The bandwidth is 0.6 times the median landmark distance. The three passes each sample 16 paths per episode. The ridge penalty is 0.1 on the summed squared errors and the KL temperature is 0.01. Each task supplies its causal features, episode length and cost. We retrain the weights. The frozen world model never changes during selector fitting.

The critic estimates the cost of a candidate under the **local** next policy. The actor samples paths under the **projected** policy in passes two and three and deploys greedily. For an old policy \(\pi\) and deployed policy \(\mu\), let \(Q^\mu\) be the actual continuation cost under \(\mu\). On records independent of the memory actions, telescoping continuation values gives

\[
J(\pi)-J(\mu)
=\mathbb E_{\xi,\pi}\sum_t(\pi_t-\mu_t)^\top Q_t^\mu
\ge\mathbb E_{\xi,\pi}\sum_t
\left[(\pi_t-\mu_t)^\top h_t
-\mathrm{TV}(\pi_t,\mu_t)\,\mathrm{span}(h_t-Q_t^\mu)\right].
\]

Here the expectation uses pools reached by the old policy. Both policies act on the current pool and public inputs with fresh randomness. The span is the largest minus the smallest component over legal actions. The bound follows by subtracting the midpoint of the error range before applying the absolute-value inequality. An arbitrary common cost offset cancels. A positive lower bound would certify improvement. The empirical comparisons do not measure the bound.

### Two distinct ablations

- [Centered regression](refinement/protocol.md) draws landmarks from all candidate roles and subtracts each episode's mean feature and target across paths at each decision. This is equivalent to eliminating an unpenalized intercept for that episode and decision. Only the slopes are used for backups. The paths can visit different pools. Centering therefore removes some variation in difficulty without guaranteeing accurate action differences. [Selection](refinement/selection.json) used held-out training groups only.
- [Neural initialization](prior/protocol.md) keeps the original features and targets. Start with frozen neural policy-gradient logits \(g\) plus a zero residual. Each update halves the previous logit and subtracts \(h/(2\tau)\). Only the residual coefficients are projected. The deployed logit includes \(g/8\), so the selector stores both models. Report the 30 neural epochs as well as the three critic passes. This comparison changes total training work.

The frozen physical world model uses an empirical response map, and the archive contains outcomes from executing candidate loads in simulation. These are shared environmental inputs. No method here requires a table of future costs for all possible **memory states**. The offline physical comparison still needs valid outcomes for the loads it queries. This does not establish learning from a single logged action or a reduction in simulator acquisition costs.
