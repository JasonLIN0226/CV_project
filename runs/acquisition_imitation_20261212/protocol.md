# L2M-style full-forecast imitation versus observed-future risk

**Development target ablation.** Freeze this protocol before the paired transfer results. Only the supervision target changes. This isolates one idea from Learning-to-Memorize. The implementation uses this project's eviction network and exact dynamic program. It does not replicate a native L2M router, feature losses, training process or benchmark.

Use the same original A0 and A6 checkpoints, rank-128 observation-only preprocessing, two-slot memory, actions, dynamic program, initial selector seeds, 30-epoch schedule and deterministic greedy deployment as the [observed-future transfer](../acquisition_transfer_20261212/protocol.md). Preserve the same GPU partition eligibility and environment selection. Record hardware and PyTorch matches per fitted pair. The two selectors have equal training updates and feasible pair forecast counts. Imitation needs one additional full-history reference forecast per training episode. Compute it once using frozen A6 at each episode's final query, then reuse it across pairs and epochs. Never show it to the selector or use it at deployment.

For each terminal pair \(m\), let \(F(m)\) be the pair's forecast and \(T\) the same frozen reader's dense-history forecast. Both represent changes from the current observation. Use the coordinate mean across all 5,120 standardized dimensions, averaging +6 and +12. The observed-future arm uses \(\|F(m)-Y\|^2\) and imitation uses \(\|F(m)-T\|^2\). The common current embedding and forecast offset cancel. Compute the latter cost with the exact output-basis Gram matrix. Numerically compare against direct decoding on real pairs before fitting.

## Primary and secondary outcomes

Evaluate both with **observed** futures on the original development families. The primary paired effect is observed-trained minus imitation-trained greedy terminal MSE. A negative interval favors observed-future training. A positive interval favors imitation. Intervals including zero are inconclusive. Include uniform reservoir, FIFO, first-two, first-and-latest and max-distance on the same frozen reader. Report masked, timestamp-matched swaps, the original A4 policy, stochastic expectations, the recent-only A0, original A4 and full A6. Repeat at the control query twenty frames earlier. Keep raw error and horizon means in the numerical report.

Analyze the clean and distractor variants separately. Average the three siblings and three prespecified seed pairs within each of the 32 development families. Use 20,000 paired family draws and 95% percentile intervals conditional on seeds and fixed swaps. These are exploratory contrasts without multiplicity adjustment. The evaluation split remains untouched.

## Descriptive identity

For the two learned policies' greedy forecasts \(S_R,S_I\), the full forecast \(T\) and the observed target \(Y\), verify for each episode and horizon
\[
\|S_R-Y\|^2-\|S_I-Y\|^2
=
\|S_R-T\|^2-\|S_I-T\|^2
+2\langle S_R-S_I,T-Y\rangle.
\]
Reuse the same forecast tensors for both losses and the inner product. A discrepancy between imitation and real rankings can arise from the alignment of the forecast difference with the dense reference's error. This is an algebraic diagnostic. It cannot establish the conditional-mean assumption or prove why the policies learned different paths.
