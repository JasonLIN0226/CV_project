# G2 · Approximating future deletion costs

**Development protocol, December 12.** How much of the value of an exact policy update survives when the selector cannot enumerate later memories? This study tests one offline policy-improvement round in the small two-view setting where exact costs can be checked. It cannot establish scalability on long trajectories or continuous memory.

## Findings

**The KL update protected the starting policy on cabinets. It did not establish an improvement over that policy.** With the same critic, KL training gained 3.38 restoration points [1.30, 5.37] over minimizing the estimated costs directly. Against unchanged B0 the difference was +0.05 [−2.96, 2.78]. For switches, KL minus direct critic training was −0.46 [−1.20, 0.00] points. These are paired development intervals across five kitchens.

| Estimator | Cabinets relative MAE | Cabinets ranking | Switches relative MAE | Switches ranking |
|---|---:|---:|---:|---:|
| Four rollouts | 0.01485 | 80.58% | 0.00495 | 82.06% |
| Critic | 0.02773 | 56.02% | 0.01014 | 53.32% |

Pairwise ranking accuracy fell by 24.55 [21.80, 27.31] points on cabinets and 28.74 [25.08, 33.04] on switches when replacing sampled returns with a learned critic. The critic must estimate the future from causal inputs. The rollouts can use the recorded continuation for each development episode. This difference measures approximation to realized trajectory costs and may include uncertainty about the future.

On cabinets the original view survived 8.74% of the time under stochastic KL selection versus 27.00% under direct critic training. Yet greedy deployment retained **some** view of the requested site 66.67% versus 49.12% of the time. Keeping a particular early view and retaining useful coverage are distinct outcomes. Four rollouts required 331,776 additional policy evaluations versus 126,720 for exact costs on this short, recombining graph.

Torch jobs 26431660 (four tests), 26431661 (six workers, 42 actors and six critics) and 26431769 (paired report) completed. [Full outcomes and intervals](../room_credit_estimators_20261212/summary.md) · [Paired estimates and seeds](../room_credit_estimators_20261212/summary.json) · [Training](../../scripts/train_scorer/room_credit_estimators.py) · [Checks](../../tests/pusht/test_room_credit_estimators.py) · [Launcher](../../torch/room_credit_estimators.sbatch)

Use the historical frozen RGB world model and the original supervised mixed selector B0 per task and seed. Use AI2-THOR cabinet and switch kitchens 1–16 for training and 21–25 for development, seeds 17, 29 and 43, four recent views, two retained views, and the [mixed feedback objective](feedback.md). Verify the world model digest and B0 deployment outcomes on the same measured transitions. Keep the goal hidden while retaining memory. Average final costs over the three possible goals because all three histories are identical through selection.

## One common update

For each history collect a stochastic prefix at each of the nine decisions using B0. Force each of the three drops from that same prefix. Estimate its current and downstream prediction cost under B0's later stochastic decisions. Share training prefixes and minibatch order. Hold the policy for future decisions fixed for this one improvement round.

| Arm | Estimator | Actor training |
|---|---|---|
| Exact | Full dynamic program | Minimize expected estimated cost |
| Rollout | Four sampled continuations per drop with coupled randomness across actions | Same |
| Critic | Causal neural regressor of centered four-rollout costs | Same |
| Energy | Same fitted critic and same scores | Fit the KL-regularized policy update |

All actors start from the same B0 weights. For the first three use the mean over prefixes of the action probability times its centered cost, summed over actions. For the last fit cross-entropy to the fixed target

\[
  \pi^+(a\mid s)\propto\pi_0(a\mid s)\exp[-\hat Q(s,a)/0.02].
\]

The temperature is fixed in Brier units. Assess the projected update by measuring KL from this target to the trained policy on development prefixes. Critic and energy share the estimator, so their action-cost accuracy must be equal. A difference in their performance isolates the actor update. Also apply the KL update to exact costs as a diagnostic. No tuning or checkpoint selection.

Use 360 actor updates in each arm. Fit the critic for 360 updates using the same width-48 scorer and regress costs centered across actions divided by 0.02. All updates use AdamW, 0.001 learning rate, 0.0001 weight decay and norm clipping at one, on 64 histories × 9 decision states. For a second comparison give exact and rollout actors 720 updates to match the combined training MACs of critic and actor. Report cost-estimation overhead separately, including the actual number of frozen-policy pool evaluations. All arms use the same cached world model and measured transition table. Benchmarking all four estimators on this small graph does not imply a rollout speedup.

## Evaluation

Measure mean absolute error of the three pairwise cost differences on common B0 development prefixes. For reference gaps above 0.000001 in absolute value, measure correct ordering with half credit for ties. Report the fraction of such comparisons. Measure exact stochastic mixed Brier under each trained policy, final greedy Brier and greedy restoration success. The first three views cover each site once. Measure the probability of retaining that particular requested-site view through the final decision, conditional on keeping it at the first, using exact policy occupancy. Reacquiring another view of the site does not count.

Report within-room paired differences, keeping seeds and all requests together. Enumerate the 3,125 ordered bootstrap samples of five rooms for unadjusted 95% percentile intervals. The primary performance contrast is energy minus critic, with identical estimates and matched compute. Improvement requires higher paired greedy restoration success. Lower estimation error alone does not establish that policy improvement works. The development intervals condition on the three seeds.
