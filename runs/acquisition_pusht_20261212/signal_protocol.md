# Does visual error reward retention or reading?
 
## Scope

This read-only diagnostic follows the prespecified development comparisons. The first two reader fits had passed numerical checks before this diagnostic was designed. No development MSE comparison had been inspected. Use the same 32 physical families per variant, final checkpoints and seed pairs. Restrict annotation access to the existing development diagnostics. Do not change the scoring target, train any model, select a checkpoint, use held-out environments or read training markers.

## Error decomposition

Each family has three sibling trajectories. They share the current predictor inputs but have different observed futures at the terminal query. Let \(Y_s\) be the future change and \(F_s\) the predicted change for sibling \(s\), each in the same standardized feature units and over both horizons. Let bars denote the family mean, and \(Y'_s=Y_s-\bar Y\), \(F'_s=F_s-\bar F\). Use coordinate-mean inner products.

\[
B=\|\bar F-\bar Y\|^2,\quad S=\mathbb E_s\|Y'_s\|^2,\quad
V=\mathbb E_s\|F'_s\|^2,\quad C=\mathbb E_s\langle F'_s,Y'_s\rangle .
\]

\[
\mathbb E_s\|F_s-Y_s\|^2=B+S-G,\qquad G=2C-V.
\]

The sibling-specific benefit \(G\) compares each prediction with broadcasting the same method's family-mean forecast to all siblings. Every common-output predictor has \(G=0\). A positive value means that varying the forecast across siblings pays off in squared error. A negative value means that the variation adds more error than it removes. Changes in \(B\) can cancel changes in \(G\). The family mean is a diagnostic reference and is unavailable to a deployed selector.

Evaluate actual terminal histories, masked histories, annotated cue pairs and the same cue pair copied from a different sibling. Include a full-history readout and its masked version. Holding the timestamps fixed permits a targeted content intervention. Nearest-target identification is computed on both horizons jointly with fractional credit for exact ties. It is a secondary readout and does not measure action success.

## Terminal pair landscape

For each two-slot reader, enumerate all legal pairs. Split them by whether either frame falls in the annotated cue window. For each episode, compare the uniform average loss over hits with the average over misses. Also compare the best hit with the best miss. Report the probability of hitting a cue under uniform retention, the exact stochastic selector, its greedy deployment, and a privileged hindsight minimum. Report the learned pair's loss relative to the best pair. Exact cue probabilities use terminal binary indicator costs in the same policy recursion used for training. Verify that the enumerated loss of the deployed pair agrees with direct decoding.

A positive hit-minus-miss difference indicates that retaining a cue is disfavored on average under the specified comparison. Some pairs may still benefit. Pair composition and age also differ across these groups. These observational contrasts cannot identify the effect of changing only one frame. Cue substitution and the sibling decomposition address content use more directly. Development losses describe the final reader's behavior and do not reconstruct the actual gradients encountered during fitting.

Report paired 95% intervals over 20,000 family bootstrap draws after averaging the three fixed seed pairs. All diagnostics are exploratory. The clean and distractor variants share families.
