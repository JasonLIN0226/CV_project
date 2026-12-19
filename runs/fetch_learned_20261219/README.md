# Does optimizing physical decisions beat predicting the outcomes?

**On new setups the neural policy trained for physical decisions beat squared forecast error and continued supervision. Full-history imitation still won among the networks.** This comparison holds the world model, candidate actions, observations, policy architecture, initialization, optimizer, number of updates and evaluation fixed for the main arms.

| Training objective | Warm start | Random start | Warm forecast MSE |
|---|---:|---:|---:|
| Imitate the full-history forecasts | **62.17%** | 48.95% | 0.0643 |
| Exact policy gradient on regret | 60.46% | **52.13%** | 0.0651 |
| Sampled regret, 40 paths | 59.96% | 51.66% | 0.0651 |
| Exact policy gradient on forecast error | 58.90% | 46.08% | 0.0648 |
| Sampled regret, 4 paths | 58.25% | 51.39% | 0.0653 |
| Fixed-survivor supervised labels | 39.90% | 39.67% | 0.0674 |
| Pairwise rank disagreement | 14.30% | 12.35% | 0.0693 |

A warm start is the same supervised 12-epoch checkpoint per seed (39.82% unchanged), followed by 24 epochs with fresh AdamW. Random starts use just the 24 epochs. We used 48 training setups, 64 development setups and 64 fresh physical setups, with 128 inventories per evaluation setup. All 45 fits were frozen before evaluation. Training is offline. At deployment each write considers two retained bytes and the incoming observation. The network sees addresses, quantized travel and impulse, role and time. Each policy chooses once among 64 possible loads. A fixed robot arm motion then has to put both pucks in their travel bands at the specified time. The simulator recorded every physical alternative under identical conditions.

## Paired success differences

| Warm comparison | Difference in points | 95% interval |
|---|---:|---:|
| Regret minus forecast error, primary | +1.56 | +0.73 to +2.41 |
| Regret minus continued supervision | +20.56 | +18.51 to +22.56 |
| Regret minus imitation | −1.71 | −2.93 to −0.50 |
| Four paths minus forty | −1.71 | −2.44 to −0.99 |
| Four paths minus imitation | −3.93 | −5.12 to −2.70 |

Intervals resample 64 setups jointly across three trained seeds and 128 inventories, keeping paired observations together. They condition on these fits. Regret beat forecast error for two of three seeds. Regret beat imitation for one of three seeds. The imitation control matches forecast outputs, an adaptation of one Learning-to-Memorize objective. Neither the full video method nor any published benchmark score is reproduced here. The ranking control uses fraction of misordered success/failure pairs with half credit for ties, as specified in the task plan. It differs from the roadmap's general logistic surrogate.

**Why the ordering changed.** Regret training yielded a unique top command more often than imitation (81.7% versus 74.0%). But those unique commands succeeded only 71.0% of the time versus 80.0% for imitation. There is a trade-off between resolving ambiguous commands and choosing a workable pair. These conditional subsets differ and give a descriptive decomposition only. The rank objective produced a tie for the top command on 99.4% of trials. Ordering many low-value commands correctly does little good if the best one is unresolved.

**Efficiency failed the joint test.** Four paths used 40% of total network training MACs including the warm start. Mean fitting time was 11.51 seconds versus 33.84 for forty paths and 25.88 for imitation. The lower bounds fell below the −2 point margin against both. Training precomputed all candidate costs, so there was no reduction in simulator work. The common cost construction and checks took 1.12 seconds, including 276,480 pair and 2,304 full forecasts. Deployment used the same network and took about 5.92 μs for both sampled arms in the compiled single-request comparison.

**Remaining gap.** The independent-arrival model-based planner achieved 76.98%, the peak rule 74.90%, full history 91.44% and no history 8.28%. That gap motivated the [separately locked cost estimator](../fetch_critic_20261219/protocol.md) on a disjoint physical split. The decision here is one irreversible commitment in modified FetchSlide. Selectors are trained on sensor tokens and the frozen world model is an empirical outcome table. Native robot benchmarks and pretrained video models remain separate claims.

[Protocol](protocol.md) · [Checkpoint hashes and training costs](lock.json) · [All seeds, controls and intervals](results.json) · [Command diagnostics](diagnostics.json) · [Physical setups](physical_receipt.json) · [Compiled timing](timing.json) · [Cost audit](costs.json) · [Selected actions](actions.npz)

**Physical replay check.** We reran the first inventory on each of the 64 new setups using fresh simulated probes. All 1,024 two-byte memories, commands and outcomes matched the archive. MuJoCo reproduced all 1,024 probes and 255 distinct launches bit for bit. Identical commands share a launch. These checks add no test observations. [Trace audit](physical_verification.json)
