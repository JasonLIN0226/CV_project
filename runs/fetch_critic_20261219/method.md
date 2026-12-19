# Learning what a retained pair will be worth

The robot inspects eight near and eight far pucks, then selects a load of one near and one far puck. There is one calibrated servo stroke. The ordered pair of observations the selector keeps must fit in two bytes. Each byte codes an address (four bits) and a response category (four bits). Travel and impulse are quantized by training-only centroids. The clock and incoming token are available to every policy. No past action log or discarded item can be retrieved.

Let $x^n_{1:T}$ be training inventory $n$ in inspection order, $T=16$, and $S$ two retained indices. The frozen empirical world model predicts a vector $q^n(S)$ of success probabilities for the 64 loads, imputing missing records. The fixed planner chooses $a^n(S)=\min\arg\max_a q^n_a(S)$. Each $y^n_a$ is a binary outcome measured by actually executing load $a$ in the simulator from a shared reset. Use the same actions, forecasts and observed outcomes for all supervision objectives.

$$
L^n(S) = \max_a y^n_a-y^n_{a^n(S)} .
$$

The first term is independent of the selector. Minimizing the expected second-term shortfall maximizes executed success on this action set, even if the world model's forecasts are imperfect. Using the full action set during offline training makes this more information-intensive than learning from a single logged action.

## How a later decision changes the value of keeping a pair

Write $z^n(S)$ for the ordered pair of role and response categories of the survivors. At deployment, candidate values use only that pair and the clock. Addresses are still stored for the final command. For each feasible prefix, fit backward in time, starting from $G_T^n(S)=L^n(S)$. The regression and decision are

$$
\begin{aligned}
D_t(z)&=\{(n,S):S\subseteq\{1,\dots,t\}, |S|=2, z^n(S)=z\},\\
V_t(z)&=|D_t(z)|^{-1}\sum_{(n,S)\in D_t(z)}G_t^n(S),\\
S_t^n(P)&=\arg\min_{S\subset P, |S|=2} V_t(z^n(S)),\\
G_{t-1}^n(S)&=G_t^n\big(S_t^n(S\cup\{t\})\big).
\end{aligned}
$$

Here $P$ contains the previous two survivors and the new measurement. On ties, evict the earliest tied item. Use the stage mean when a cell is empty. The next measurement appears in the **training return** for the prior decision. Deployment never sees the future. The minimum uses the fitted values shared across histories before the realized return is taken. Minimizing the realized cost separately on each training trajectory would grant hindsight.

For fixed survivors the label is $G_t^n(S)=L^n(S)$ for every step. This removes all effects of future evictions with the same table class and data. For the soft variant, set $p(S|P)\propto\exp[-V_t(z^n(S))/\lambda]$ and include the expected subsequent cost plus $\lambda D_{\mathrm{KL}}(p\|\mathrm{Uniform})$ in the backup. The preregistered deployment takes the modal action. The training guarantee for an exact soft update does not automatically apply to that greedy policy.

## Scope

The table is a fitted cost estimator trained over all feasible pairs. It reuses the same training samples in later fits and weights feasible pairs uniformly within a cell. It merges different addresses, orders of deleted records and physical setups. These assumptions make it an approximation to a history-dependent value function. There is no assumption that future arrivals are independent. This differs from the model-based planner, which integrates over a fitted independent response distribution. It also differs from on-policy sampling, which weights states by how often the current policy reaches them.

With $C$ role-response categories, the deployed policy needs $(T-2)C^2$ ranks and three lookups per write. Here $C=32$, so deployment uses 28,672 bytes of static ranks, the common 2,312-byte decoder and two bytes of changing state. The training implementation enumerates $\binom{T}{2}$ terminal pairs per inventory and $\binom{T}{3}$ possible deletion pools across the sequence. Larger budgets need a different estimator. The speed measurement covers command selection after tokenization, excluding simulation and sensing.
