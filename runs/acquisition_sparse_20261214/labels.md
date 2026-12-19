# B0 supervision from sampled pools

**The original two-slot B0 labels can be computed without a table of every pair.** On eight training histories per rendering the sparse and exhaustive calculations gave identical float32 costs and deletion probabilities. The sparse version used 12–17% of the exhaustive memory-dependent forecasts. This check covers label generation for supplied pools. The supervised initializations in the [registered experiment](protocol.md) still came from dense preprocessing.

[Generator](../../scripts/train_scorer/acquisition_sparse_labels.py) · [Reference tests](../../tests/pusht/test_acquisition_sparse_labels.py) · [Original supervision](../../scripts/train_scorer/acquisition_pusht_crossover.py#L126-L147)

## What the labels mean

At decision $t$ in episode $r$, the pool is $(i,j,a)$ where $0\le i<j<a=t-4$. In deletion order the survivor pairs are $(j,a),(i,a),(i,j)$. Let $q_r$ be the final prediction clock and $e_r(u,p)$ the frozen A6 mean squared error averaged over +6 and +12 at clock $u$ with pair $p$. Recent frames, planned actions and observed targets change with $u$. The survivors stay fixed.

$$
C_r(t,p)=\sum_{u=t}^{q_r} w_r(u)e_r(u,p),\qquad
y_k=\operatorname{softmax}_k\!\left(-\frac{C_k-\bar C}{\max(\operatorname{sd}_{\rm pop}(C),10^{-6})}\right).
$$

Terminal supervision has $w_r(q_r)=1$ and zero earlier weights. Mixed supervision assigns $1/2$ to the last clock and $1/[2(q_r-6)]$ to each earlier clock. A single-decision trajectory puts all weight on its only query. The original weights are preserved without renormalizing the suffix. These are fixed-survivor labels. The later RL objective lets the selector change the survivors again.

## Exact sparsity and cost

Group requests by episode and survivor pair. For each distinct group $g=(r,p)$ let $m_g$ be its earliest sampled decision. Terminal supervision evaluates only $(r,q_r,p)$. Mixed supervision evaluates the union of the requested suffixes, exactly $[m_g,q_r]$. Starting with zero after $q_r$, the reverse recurrence $C_r(u,p)=w_r(u)e_r(u,p)+C_r(u+1,p)$ agrees by induction with the original held-cost recurrence for every requested position. Gather all labels back in their original order, keeping duplicate training examples.

For $P$ pools, $G\le3P$ distinct groups and at most $T$ decisions per episode, the memory-dependent forecast count is

$$
U_{\rm terminal}=G,\qquad
U_{\rm mixed}=\sum_g(q_{r(g)}-m_g+1)\le 3PT.
$$

The mixed count is also bounded by the exhaustive total $\sum_r[\binom{T_r+3}{3}-1]$ for $T_r=q_r-5$. If $P$ grows linearly with $T$ per episode, the mixed forecast upper bound is quadratic instead of cubic. Querying every pool can erase the saving. Grouping and sorting take $O(P\log(P+1)+U\log(U+1))$ work with fixed-size keys, and accumulation takes $O(U)$ work. Excluding frozen inputs, outputs and working arrays use $O(P+U_{\rm batch})$ space for fixed feature width and model size. A batch contains complete episodes. The recent component is shared per requested episode and clock. Forecast counts alone do not determine wall time.

## Training-only check

The check used PyTorch 2.7.1, one local CPU thread, frozen A6 seed 17, sampling seed 113, and the first eight training rows independently for each rendering. [The first-round sampler](../../scripts/train_scorer/acquisition_pusht_warm.py#L63-L75) ran five behavior policies and selected up to 12 random clocks plus the final clock. Each rendering yielded 510 pools. Counts are per schedule and rendering. A forecast scores both horizons.

| Rendering | Schedule | Requests before reuse | Distinct forecasts | Full table once | Recent component rows |
|---|---|---:|---:|---:|---:|
| v5b | Terminal | 1,530 | 1,079 | 8,838 | 8 |
| v5c | Terminal | 1,530 | 1,090 | 8,838 | 8 |
| v5b | Mixed | 34,068 | 23,905 | 142,968 | 361 |
| v5c | Mixed | 34,068 | 24,003 | 142,968 | 361 |

Forward hooks verified every count. The generator never loaded a pair table. The test separately rebuilt a tiny exhaustive reference in memory using the original terminal calculation, all-clock tables, held-cost recurrence and [soft labels](../../scripts/train_scorer/pusht_feedback.py#L198-L206). For each of the four comparisons the maximum absolute errors in costs and probabilities were zero, with zero changes of preferred deletion. Four synthetic tests cover all short-trajectory pools, repeated requests, ties, the single-decision case, the original terminal target source and rejection of illegal inputs.

The crossover code [overrides terminal costs](../../scripts/train_scorer/acquisition_pusht_crossover.py#L58-L65) with those computed from the original training package. The projections there and in the all-clock package differ by up to $3.05\times10^{-5}$ on v5b training rows. The generator uses the original terminal targets and the all-clock targets elsewhere. Different batching, devices and nearly tied costs can change floating-point probabilities. Exact mathematical equivalence on given pools does not guarantee identical subsequent training trajectories or checkpoint bytes.

For use in the three supervised rounds, call `FixedSurvivors(*training_package(work, version, seed))` once, then `labeler(new_states, mixed=True).probabilities` for each new sample from `W.sample`. Appending labels in sample order avoids relabeling earlier pools. Calls do not cache overlapping forecasts across rounds. This check did not refit the selector, open development data or estimate full-run timings.

## Reproduction

From the repository root, the demo prints the sparse counts and hashes. The last command separately runs the small exhaustive comparison on both training prefixes.

```sh
export PYTHONPATH=src:.:tests/pusht OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
~/miniconda3/envs/pretrain/bin/python -B scripts/train_scorer/acquisition_sparse_labels.py --version v5b
~/miniconda3/envs/pretrain/bin/python -B tests/pusht/test_acquisition_sparse_labels.py -v
~/miniconda3/envs/pretrain/bin/python -B -c 'from test_acquisition_sparse_labels import training_prefix; training_prefix("v5b"); training_prefix("v5c")'
```
