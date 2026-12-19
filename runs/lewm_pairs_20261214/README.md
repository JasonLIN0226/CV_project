# Which two observations could help frozen LeWM on PushT?

**Two observations can carry useful information. A fixed schedule already captures much of the difference between sibling futures.** A pair chosen using the observed futures, with common times across each setup's three siblings, reduces projected MSE from 0.0181895 with memory masked to 0.0179125. Choosing one schedule from training data instead yields 0.0183561. Almost the entire gap between these choices comes from error in the shared forecast for each setup.

The hindsight rule depends on future outcomes. It gives an optimistic bound on the available pairs. A deployable selector's ability to close the gap remains untested. The [previous acquisition decision](../lewm_rate_20261214/README.md) stands.

![Paired contrasts with masked memory and the fixed schedule](pairs.png)

[Predeclared protocol](protocol.md) · [Training-only schedule](fixed.json) · [Individual fits](evaluation.json) · [All paired intervals](paired.json) · [Pair tables and residuals](pairs.npz) · [Compute and reproduction](reproduction.md)

## Holding the model fixed

All rows use the same 32 public development setups of three siblings, with the original images at q−10, q−5 and q, their planned action blocks, and forecast target q+5. We report MSE across 192 projected coordinates. Each fitted full-rate adapter is frozen and shared across both write streams. Native writes occur as images leave the native window. Full-rate writes also accept intervening images on arrival. A0 and A-empty are the original frozen model alone and the separately trained empty adapter.

| Memory at the forecast | Native writes | Full-rate writes |
|---|---:|---:|
| A0 | 0.0383914 | 0.0383914 |
| A-empty | 0.0188304 | 0.0188304 |
| Same full-rate adapter, memory masked | 0.0181895 | 0.0181895 |
| All available records, over budget | 0.0183489 | 0.0182934 |
| Uniform pair, exact expectation | 0.0184244 | 0.0184235 |
| Last two writes | 0.0184184 | 0.0184028 |
| Two writes at fixed positions chosen on training data | 0.0183858 | 0.0183561 |
| Family hindsight, one pair per setup and seed | 0.0180435 | 0.0179125 |
| Episode hindsight, one pair per sibling and seed | 0.0179573 | 0.0177837 |

Both hindsight rules search every eligible pair against the observed target. Family hindsight minimizes mean error over all three siblings. It cannot assign timestamps that identify which sibling is being predicted. It can still use the family's actual outcomes to find a favorable adjustment to the setup's forecast. Episode hindsight can additionally communicate an individual outcome through the choice itself. The three episode choices agree in only 6 of 96 full-rate family-by-seed cases and 15 of 96 native cases.

The fixed schedule retains the second and third native offers or the fifth and ninth full-rate offers. These are positions in the actual write stream. Across 2,160 training episodes and three seeds, these pairs minimized training MSE among ordinal pairs valid in every training episode. We locked them before loading the development pack in this study.

The deployable full-rate schedule shows no clear advantage over FIFO, uniform pairs or the complete archive. The [paired intervals against all controls](reproduction.md) also distinguish performance relative to A0 from the effect of supplying history to an already adapted model.

## Does the content matter at the chosen times?

We kept each recipient's selected timestamps, target, native inputs and action plan fixed. At timestamps strictly earlier than q−10, we replaced its records with the corresponding records from another sibling. Both alternate siblings were tried without reselecting the pair. An increase after swapping means that the original records carried useful information at those times.

All differences below are in **10⁻⁶ projected MSE** with paired 95% family intervals. Negative differences favor the first condition.

| Comparison | Native writes | Full-rate writes |
|---|---:|---:|
| Family hindsight minus masked | −146 [−323, +69] | −277 [−454, −66] |
| Episode hindsight minus masked | −232 [−413, −13] | −406 [−590, −191] |
| Family hindsight minus its own swap | −138 [−247, −52] | −268 [−413, −148] |
| Episode hindsight minus its own swap | −196 [−336, −86] | −347 [−496, −220] |
| Training schedule minus its own swap | −178 [−291, −83] | −263 [−407, −140] |

Full-rate family hindsight after the swap ends up close to masking, a difference of −9 [−201, +226]. In the 14 setups whose siblings were indistinguishable from native early observations, the family rule's original-minus-swapped effect changes from essentially zero at native stride to −262 [−515, −89] at full rate. In the other 18 it is −273 [−449, −130] at full rate. These subgroups are exploratory.

Allowing different timestamps per episode improves on family hindsight by 129 [97, 170] at full rate. After the swaps, the advantage is 50 [−24, 151]. There is no clean way to assign the entire episode gain to identifying useful frames. Hindsight can match a forecast to a realized target even when that match cannot be anticipated.

Changing from native to full-rate writes reduces the family minimum by 131 [93, 173] and the episode minimum by 174 [132, 218]. The full-rate stream includes every native candidate, so a lower minimum is mechanically easier to obtain. These numbers cannot establish a causal benefit of observing more frames.

## What is missing from the fixed schedule?

For sibling residuals $e_j$ and their mean $\bar e$, the family MSE is the sum of $\|\bar e\|^2/192$ and $\sum_j\|e_j-\bar e\|^2/(3\cdot192)$. The first term measures error in the mean forecast for the setup. The second measures error in the differences among its three futures.

| Full-rate contrast, 10⁻⁶ MSE | Family mean | Sibling differences | Total |
|---|---:|---:|---:|
| Fixed schedule minus masked | +294 [+76, +580] | −127 [−210, −61] | +167 [−58, +451] |
| Family hindsight minus masked | −147 [−320, +61] | −130 [−211, −65] | −277 [−454, −66] |
| Family hindsight minus fixed schedule | −441 [−589, −321] | −2 [−28, +21] | −444 [−587, −327] |
| Family hindsight minus full archive | −451 [−585, −334] | +70 [+36, +110] | −381 [−520, −255] |

The full archive captures sibling differences best among these three rules. The fixed schedule recovers a smaller but measurable part of that signal. Both worsen the family mean relative to masking. The family oracle can use the observed future to reduce this cost. This diagnosis explains where the average gap occurs, while leaving open whether a causal policy can recognize those helpful adjustments.

Estimates average over siblings and adapter seeds 17, 29 and 43 within each family. We use 20,000 paired family bootstrap draws, seed 941, conditional on these fits and the selected training schedule. Intervals are exploratory and unadjusted. Rounding is independent across columns. The study used development observations only for evaluation. It made no new physical decisions, trained no selector and accessed no confirmation families.
