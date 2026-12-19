# E3 · What can one addressed station record achieve?

This development diagnostic follows the [budget screen](protocol.md) and [E3 criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification). Job 26503455 and its results were known when this check was specified. Its 24-byte control reached 63.58% success. Perfect choice among the 16 actions reached 74.79%. The question is whether a single addressed record with the archived recent-only fallback could clear the required 10 percentage point margin.

## Scope

Use the same 16 adjacent development station pairs, six siblings per station, five equiprobable angles, fitted seeds 17, 29 and 43, 16 open-loop pushes, 32 commands and ±4° success rule. At most one station receives a 24-byte record. The requested station and angle are revealed **after** all writes. If the unserved station is requested, it must use exactly the archived recent-only action for that station, angle and fitted seed. The other station's record, its contents and the allocation decision cannot change this fallback.

The budget comparison assumes every writer receives the current transition $(p_{t-1},a_{t-1},p_t)$ as common live input. This allows the streaming control to accumulate two 12-byte states with no saved previous pose. A stream of single poses would require separate accounting for that pose. The last four query poses and incoming commands are supplied only for the requested station after all writes. Each real decision uses one outcome-model call with a transient 16 × 5 output. No earlier action lookup, simulator interaction, new model call or fitting is used in this diagnostic.

## Upper bounds

For station $s$, sibling $i$, development pair $f$ and fitted seed $k$, define

$$
C_{fsi}=\tfrac15\sum_g\max_a y_{fsiag}, \quad
R_{fsik}=\tfrac15\sum_g y_{fsi,r_{fsikg},g}, \quad
D_{fsik}=C_{fsi}-R_{fsik}.
$$

$y$ is binary factual success and $r$ is the archived recent-only action. Use both stations' factual outcomes at their own geometries. Interventional outcomes are excluded. Write $C$ for the mean of $C_{fsi}$ and average each expression below over $f,k$ and all 36 independent sibling pairs $(i,j)$.

$$
U_A=E[(C_{fAi}+R_{fBjk})/2],\qquad
U_B=E[(R_{fAik}+C_{fBj})/2].
$$

These fixed-address bounds grant perfect action choice for the served station. They also bound any randomized allocation independent of the histories and fitted seed with the same frozen fallback, via $\max(U_A,U_B)$. For adaptive assignment, permit the bound to use both stations' entire factual outcome tables to allocate the record but require **one address across all possible requests and angles**.

$$
U_{\rm adaptive}
=\tfrac12 E\max\{C_{fAi}+R_{fBjk},R_{fAik}+C_{fBj}\}
=C-\tfrac12 E\min\{D_{fAik},D_{fBjk}\}.
$$

Conditional on the pair of histories and fitted seed, either allocation gives at most its corresponding term because the fallback is fixed and served success cannot exceed factual best. A randomized address averages those terms and hence cannot improve the maximum. Taking expectations gives the bound. The evaluator grants free addressing even if a real adaptive writer would have to encode its address within the cap. These relaxations make this an upper bound. It is neither a feasible selector nor a fitted causal or hindsight reference. Never condition the address on the eventual target or goal. No privileged assignment is exported.

## Validation and interpretation

Verify hashes of the earlier study, code, manifests and archived choices. Rebuild success from the factual branches, check the original ±8° labels and replay the ±4° anchors and control statistics. Verify the fixed bounds directly by station and the adaptive result by both formulas. Report per-pair values and paired percentile intervals from 20,000 joint resamples of the 16 whole pairs with seed 12012. These exploratory intervals condition on the fitted seeds. They do not correct for choosing the strongest screened control.

For each bound $U$, compare $U-R$ with $0.7(F-R)$ and $U-S$ with $0.10$, where $R,F,S$ are archived recent, full and strongest eligible simple scores. A strict shortfall on either criterion excludes that class on this finite table. Equality stays open. Evaluate with integer success counts. Clearing both necessary checks proves no positive result. The bounds do not cover arbitrary 24-byte codes, joint summaries, adaptive predictions for the unserved station, an alternative fallback, an address chosen after target reveal, different actions, feedback control or new families.
