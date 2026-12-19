# More observations reveal the hidden difference, while overall forecast accuracy remains unresolved

**The pretrained LeWM model with a residual adapter uses early history on clean PushT.** Sampling the writer at every frame made the three siblings distinguishable in all 32 development setups, up from 18 at native stride. Under the same fitted adapter, substituting early observations from a different sibling increased projected MSE by 0.000383 [0.000221, 0.000577]. The substitution preserved the current images, action plan, memory times and actual future being scored.

**The full archive still failed the [acquisition criteria](protocol.md).** It beat a separately trained empty adapter. Masking memory at evaluation in the same model gave a slightly lower mean error, with an inconclusive difference. There is no clear average improvement over a native-rate archive. This stops the study before a learned selector. All results use frozen world-model weights on public development cases. The larger archive exceeds the two-slot budget.

![Two paired tests on the same three fitted full-rate adapters](signal.png)

[Original native study](../independent_lewm_20261212/acquisition.md) · [Matched results](matched.json) · [Original weights](archived.json) · [Sibling swap](sibling.json) · [Error decomposition](decomposition.json) · [Verification](verification.json) · [Jobs and costs](reproduction.md)

## 1. What did the extra observations buy?

The [public short-context world model](../independent_lewm_20261212/interface.md) and its three input images at t−10, t−5 and t are fixed. Each image still has the original outgoing five-action block. The terminal forecast goes from the last pre-push image q to q+5. The ordinary control goes from q−5 to q. MSE is in the original 192-dimensional projected representation.

In the native stream, the historical writer receives the image leaving the three-frame context every fifth step. The added stream also offers each intervening image when observed. That requires no extra queue. A bounded rule keeps at most two embeddings with timestamps, 1,552 bytes. Even A0 and A-empty are charged for the additional view, which they discard. At q the unrestricted archive now has 48–54 records instead of 8–9.

**Same weights, different observation cadence.** Replaying the original three native-trained adapters with the full archive changed terminal error from 0.017844 to 0.017828. Full rate minus native was −0.000016 [−0.000039, +0.000005]. The projected early histories at native stride distinguished the same 18 families found in the original RGB audit. All 32 had distinguishable early histories at full rate in both RGB and standardized projected embeddings. We count two projected histories as distinct when their largest absolute component difference exceeds 0.0001.

For the 14 families where the additional frames restored a difference, the original adapter's error fell by 0.000049 [0.000014, 0.000087]. For the other 18, it changed by +0.000010 [−0.000010, +0.000031]. These small subgroups are diagnostic. They do not replace the all-family result.

## 2. Does training the adapter at full rate improve the forecast?

We trained new matched residual adapters on 720 independent training families. All three arms started from the same weights per seed, used the same update budget, batch order and two queries, and shared the original preprocessing. The empty arm saw zeroed slots at training and evaluation. The native and full-rate arms trained on mixtures of valid histories. We then froze each adapter and changed only its provided history within a column. The [per-episode arrays](matched.npz) retain all three seeds.

| History presented | Native-trained, native stream | Full-rate trained, full-rate stream | Ordinary, full-rate stream |
|---|---:|---:|---:|
| A0 frozen world model | 0.038391 | 0.038391 | 0.005544 |
| A-empty, separate matched fit | 0.018830 | 0.018830 | 0.002886 |
| Shared adapter masked | 0.018133 | 0.018189 | 0.002769 |
| Uniform two records, exact mean | 0.018272 | 0.018423 | 0.002794 |
| FIFO | 0.018282 | 0.018403 | 0.002779 |
| First and last writes | 0.018308 | 0.018443 | 0.002776 |
| Largest pairwise distance | 0.018257 | 0.018425 | 0.002770 |
| All eligible observations | 0.018257 | 0.018293 | 0.002813 |
| All ages, another family’s contents | 0.018540 | 0.018578 | 0.002970 |

The first two columns use the same predictions from A0 and the same A-empty checkpoint. The other rows use separate rate-matched heads across columns, so their difference includes both training and deployment cadence. Section 1 isolates deployment cadence alone. The native CPU fits are a replication under shared CPU settings. Their raw differences from the earlier GPU fits cannot be attributed to cadence.

| Terminal full-rate archive minus comparator | Projected MSE difference [paired 95% interval] |
|---|---:|
| A0 | −0.020098 [−0.025188, −0.015296] |
| A-empty | −0.000537 [−0.001044, −0.000044] |
| Same adapter masked | +0.000104 [−0.000136, +0.000398] |
| Different family, matched ages | −0.000285 [−0.000574, +0.000080] |
| Native archive, native CPU fit | +0.000036 [−0.000308, +0.000401] |

The ordinary control passed. Its full archive minus 1.05 times A0 was −0.003008 [−0.003379, −0.002625]. The terminal criteria required an upper bound below zero for every comparison above. Three intervals include zero.

## 3. Why does the total error hide a useful signal?

For each physical setup, define the forecast residual for sibling j as eⱼ = predictionⱼ − targetⱼ and let ē be the mean of the three residuals. With d = 192, the family error is exactly

$$
\frac{1}{3d}\sum_{j=1}^3\|e_j\|^2
=\frac{\|\bar e\|^2}{d}+\frac{1}{3d}\sum_{j=1}^3\|e_j-\bar e\|^2.
$$

The first term measures error in the shared forecast across the three variants. The second measures how well the model predicts differences between their futures. Comparing the full-rate archive with the **same adapter masked** isolates archive use.

| Component | Correct full archive minus masked archive |
|---|---:|
| Error in sibling differences | −0.000200 [−0.000307, −0.000112] |
| Error in the family mean | +0.000304 [+0.000084, +0.000593] |
| Total error | +0.000104 [−0.000136, +0.000398] |

The centered improvement amounts to 3.27% of the 0.006117 projected variation among sibling targets. The estimated family-mean penalty more than offsets the centered improvement. Relative to the native archive with a native CPU fit, the corresponding changes are −0.000166 [−0.000258, −0.000091] and +0.000202 [−0.000142, +0.000563]. The decomposition locates an error trade-off. It cannot identify which architectural or training choice causes it.

## 4. What if the history comes from the same setup but the wrong sibling?

A [supplementary test](sibling_plan.md) was designed after inspecting the original-weight replay. It averages over both alternative siblings within the same family. Only the historical contents change. The early intervention swaps observations from strictly before q−10. A placebo replaces the more recent eligible observations while preserving the native window. The numbers below are increases in projected MSE after the early swap.

| Matched CPU fit | All 32 families | 14 newly distinguishable families |
|---|---:|---:|
| Full archive, native stride | +0.000063 [+0.000022, +0.000118] | Within 0.000000001 of zero |
| Full archive, full rate | +0.000383 [+0.000221, +0.000577] | +0.000333 [+0.000137, +0.000619] |

On the full-rate archive, the later swap changed the average by about 10⁻¹². The full-rate two-slot FIFO and endpoint rules had essentially no response to the early swap. The largest-distance rule's point estimate was about 0.000006. The weak response with two records could come from selection or from how the adapter reads those records. A wrong sibling can be worse than the right sibling even when masking works equally well overall. This explains why the swap evidence is informative but insufficient to establish acquisition.

All reported intervals use 20,000 paired family bootstrap draws after averaging over three siblings and adapter seeds 17, 29 and 43. They condition on these fits and on the inter-family donor assignment. There was an eligible donor for every swap. Intervals are exploratory and unadjusted. No confirmation families, v5c cases, learned selector training, newly executed actions or simulator calls entered the study.
