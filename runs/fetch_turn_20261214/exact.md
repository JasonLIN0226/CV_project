# How far can records about individual packages go?

**Under a late uniform request and a committed push, a station-local memory that serves at most three packages cannot meet the ten-point criterion in this development bank.** This remains true if any package with a record gets perfect control and each package without one uses its best possible response to being skipped. Eight packages with a correction at tick six remain unresolved.

The [station design](stations.md) combines recorded FetchPush trials. At each fixture, each station independently draws one of 18 equally likely hidden settings. All stations use the same initial geometry and calibration schedule. One uniformly sampled station, one of two faces and one of five angles are requested after storage. A success is a 30 mm placement within 10° of the requested yaw, satisfying the original workspace and upright tests.

## A bound independent of the two tested decoders

The packed GRU holds one learned code per station, with 24 bits altogether. A local record system can serve up to B stations. We even grant a third record with free addressing, plus a controller that knows the hidden physics at every served station. Percent success is followed by an upper bound on the gain over the packed GRU in percentage points. These numbers bound performance. They do not show that the ideal scores are achievable.

| Stations | Bits per GRU state | Packed GRU | B = 2 ceiling | Gain limit [95%] | B = 3 ceiling | Gain limit [95%] |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 | 65.49 | 73.09 | 7.60 [6.82, 8.41] | 73.09 | 7.60 [6.82, 8.41] |
| 4 | 6 | 63.42 | 66.52 | 3.10 [2.31, 3.87] | 71.34 | 7.92 [7.17, 8.66] |
| 8 | 3 | 54.62 | 58.99 | 4.37 [3.63, 5.09] | 63.53 | 8.91 [8.22, 9.60] |

**Scope.** Selection may inspect the entire joint outcome table. The set of served stations is fixed before the request. A missed station sees the fixture, its name, face, goal and the fact that it has no record. It can exploit what omission reveals. It cannot read other stations’ records, slot identities, a shared summary, a record count, a data-dependent clock or any other history. Such channels can communicate information about unserved stations. The bound concerns this addressing rule, regardless of the contents of each served station’s memory. It does not cover general 24-bit encoders. A policy that learns the requested station before writing also falls outside this result.

### Proof

Fix a fixture and condition on any random coins independent of the hidden settings. Write $S$ for station count, $n=18$ for settings and $G=10$ for requests per station. Let $u(z,a,g)$ be measured success and $v(z,g)=\max_a u(z,a,g)$. For a station whose fallback action map is $f$, define

$$L_f(z)=\sum_{g=1}^G [v(z,g)-u(z,f(g),g)].$$

This counts attainable successes the fallback misses. Each station may use a different $f$. We optimize over all such maps, including ones designed around which stations the writer skips. For each realized joint setting, an all-knowing writer may serve the $B$ largest misses, leaving the sum of the other misses, denoted by $R_B$. Thus the actual expected misses are at least $\mathbb E R_B$. This grants outcome-dependent service, so the no-record event need not be independent of the physical state.

For each integer $t=0,\ldots,G$, minimize the total clipped misses over every fallback. An exact computation uses all $2^{18}$ subsets $D$ of physical settings

$$h(t)=\min_f\sum_z\min(L_f(z),t)=\min_D\left[t(n-|D|)+\sum_g\min_a\sum_{z\in D}(v(z,g)-u(z,a,g))\right].$$

For a fixed map, pay either its actual misses or the cap at each setting. On the untrimmed settings $D$, the action can then be optimized separately for each request. The minimum of these affine functions is concave and nondecreasing, with $h(0)=0$ and slopes in $[0,n]$. Hence $q_t=(h(t)-h(t-1))/n$ is a valid survival function for an integer random variable $X$ with $\Pr(X\ge t)=q_t$. By summing tails, $\mathbb E\min(X,t)=h(t)/n\le\mathbb E\min(L_f,t)$ for every map and cap.

With other misses fixed, $R_B$ as a function of a single miss $x$ equals a constant plus $\min(x,t)$, where $t$ is the $B$-th largest other miss, or zero if $B\ge S$. Before assignment, station settings are independent conditional on the fixture. Therefore replacing each station’s miss by an independent copy of $X$, one at a time, can only lower expected residual misses. The minimizing maps for different caps need not coincide, which makes this a relaxation. At each level $t$ the number of surrogate misses at or above that level is $N_t\sim\mathrm{Binomial}(S,q_t)$. Removing the largest $B$ discards up to $B$ at each level. This proves

$$\Pr(\mathrm{success})\le\frac{\sum_{z,g}v(z,g)}{nG}-\frac1{SG}\sum_{t=1}^G\mathbb E[(N_t-B)_+].$$

### What if the controller can change course?

We also let each unserved station commit only to an initial stroke and choose the best continuation with perfect state knowledge at tick six. The same proof applies after replacing each of the four prefix returns with the best of its four continuations. The comparator remains the original packed GRU choosing a complete command. Matching its feedback capability could further reduce headroom.

| Stations | B = 2 ceiling | Gain limit [95%] | B = 3 ceiling | Gain limit [95%] |
|---:|---:|---:|---:|---:|
| 2 | 73.09 | 7.60 [6.82, 8.41] | 73.09 | 7.60 [6.82, 8.41] |
| 4 | 70.44 | 7.02 [6.21, 7.82] | 72.54 | 9.12 [8.37, 9.89] |
| 8 | 66.33 | 11.71 [10.89, 12.53] | 69.11 | 14.49 [13.73, 15.27] |

## Exact expectations for the frozen models

The [original calculation](address.md) used 32 balanced blocks of 18 joint profiles per fixture. The following expectations include all possible independent draws. Every stored subset is common to the ten requests. The set model consumes up to B records. The GRU restarts from its initial state and consumes the same kind of retrieved subsequence, despite being trained on complete streams. The GRU and set model have different deployment functions. The success columns are privileged ceilings in percent. The paired difference is in percentage points.

| Stations | B | Set model | GRU in time order | GRU in best order | Better model in time order | Better model and order | Model and order per request | Fixed empty model | Fixed empty minus packed GRU [95%] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 65.89 | 59.28 | 59.40 | 66.77 | 66.77 | 68.22 | 68.14 | 2.65 [2.02, 3.30] |
| 2 | 3 | 69.32 | 63.05 | 63.28 | 69.75 | 69.76 | 70.69 | 70.68 | 5.19 [4.59, 5.82] |
| 4 | 2 | 59.40 | 54.22 | 54.27 | 60.72 | 60.72 | 61.96 | 61.01 | -2.41 [-3.24, -1.55] |
| 4 | 3 | 63.62 | 57.55 | 57.64 | 64.69 | 64.69 | 66.09 | 65.67 | 2.25 [1.57, 2.94] |
| 8 | 2 | 53.96 | 50.36 | 50.38 | 55.54 | 55.54 | 56.41 | 54.77 | 0.15 [-0.55, 0.85] |
| 8 | 3 | 57.19 | 52.67 | 52.70 | 58.61 | 58.61 | 59.69 | 58.43 | 3.81 [3.19, 4.44] |

We checked all 1, 8, 56 and 336 distinct ordered sequences for zero to three records. Reordering changed 0 action choices for the set model. The best shared order uses the realized outcomes averaged over the ten requests before choosing a permutation. The per-request choice lets an oracle pick the decoder and order after receiving the request, without changing the retained records. The three columns that freely mix models permit choosing the decoder using outcomes even for an empty station. That extra information falls outside the station-local theorem. The fixed-empty check restores the set model whenever a station has no records and allows per-request choice at served stations. Every such score, along with every single-model score, lies below the corresponding local bound on each fixture and seed. All bounds permit using fewer than B records. The order sensitivity grants free order information.

For fixed decoder permissions let $V_z(j)$ count the best number of successes for setting $z$ using $j$ records. Start from a zero vector and, for each new station, update the best total at capacities $k=0,1,2,3$ by

$$D'(k)=\max_{0\le j\le k}\{D(k-j)+V_z(j)\}.$$

Subtract the empty-record total before grouping identical vectors. Each of the 18 possible outcomes increments the mass of its successor by the current vector’s multiplicity. The expected empty-record total is added back exactly. At most 93 distinct vectors sufficed at any layer. Multiplicities sum to 18 raised to the number of stations, reaching 11,019,960,576 assignments at eight stations. Integer arithmetic is used until division by the number of assignments and requests.

## Checks and interpretation

- Direct enumeration of record allocations reproduces all 2,592 archived chronological fixture, method, seed and capacity estimates on the sampled blocks. The largest shift in an overall chronological mean from replacing sampling with the full product was 0.0135 percentage points.
- We also enumerated every joint assignment at two stations on all fixtures, and at four stations on the first fixture, for each model variant and seed. Integer totals matched the recursion. Reconstructing the packed control from its frozen GRU, training-only centers and an index per station reproduced each archived fixture score.
- On 12 small random outcome tables we enumerated all 4,096 combinations of station-specific fallback maps and all 256 joint settings for each table. The clipped-miss bound always held. A weaker check in the data file lets the oracle assign service separately for each pair in a partition of the ten requests. It optimizes all two-request fallback maps by their probabilities of one or more misses and two misses. It then uses the tightest such partition.
- The 95% intervals resample 48 development fixtures 20,000 times using seed 191223 after averaging over fitted seeds 17, 29 and 43. These are exploratory intervals conditional on the fitted models, without adjustment for multiple comparisons. Exact integration removes sampling error over assignments within a fixture. It leaves uncertainty over new fixtures and dynamics.
- The figures use instrumented calibration and the original action tables. No additional simulation or training took place. This is a test of how much a local addressing scheme can retain on these distributions. It does not establish superiority of a learned selector.

[Audit code](../../scripts/aggregate_results/fetch_turn_exact.py) · [Per-fixture and per-seed results](exact.json) · [Original balanced sample](address.json) · [Simulator checks](audit.md)
