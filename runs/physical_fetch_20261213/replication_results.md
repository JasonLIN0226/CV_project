# A compact estimate leaves at most 4.44 points for better action choice

**On 48 fresh development setups, the robot succeeded on 1,655 of 2,160 requests with 146 bytes of memory.** Choosing the best physically available launch with knowledge of every outcome would succeed on 1,751. That leaves 96 additional successes. The roadmap's ten-point margin requires 216. This independently repeats the [original 4.07-point gap](length_results.md) on new setups and rules out this configuration for training a selector under E3.

![Physical success at five calibration lengths and under sensor perturbation](replicate.png)

[Frozen replication design](replicate.md) · [Physical records](replicate_banks.json) · [Actions and intervals](replicate.json) · [Independent audit](replication_audit.md) · [Reproduction](reproduction.md)

## What the robot had to remember

In this modified FetchSlide scene, the arm probes two pucks separately, with a reset between launches. After exploration, one of five displacement goals is revealed. The robot strikes the near puck to move the far one by 60, 110, 160, 210 or 260 mm. Each of 16 allowed releases starts from the same restored state for a given physical setup. Success requires landing within 50 mm of the 3D goal without a table violation. The calibration and joint launch commands have disjoint amplitudes.

We crossed three mass and friction profiles per puck to produce nine alternatives per fixture with identical recent inputs. There was no common optimal action across alternatives in **67.50%** of setup–goal groups, allowing for ties. The best action shared across each group scored 63.94%. Letting each physical alternative choose its best action raised that to 81.06%, a gain of 17.13 points [14.44, 19.86]. This F1 estimate differs from the performance of the fitted recent-only policy at 49.17%. Its modeling error also contributes to the measured gains over recent observations.

The instrument outputs a command tag and 26 pairs of longitudinal gripper and puck displacements at 0.1 mm resolution. The two-record limit is 210 bytes including tags. The final geometry becomes available at the query. All methods use the same physical outcome model. The inverse and outcome models use physical labels from **training fixtures only**. This is an instrumented, supervised identification diagnostic. It provides no evidence of a trained selector beating learned baselines on a pretrained visual world model.

## Where the additional information goes

All success rates are percentages. The final column is the maximum possible improvement over the accumulated estimate in percentage points, with paired 95% intervals.

| Probes | Running mean | Causal pair | Two fastest by puck | Accumulated estimate | Maximum gain [95%] |
|---:|---:|---:|---:|---:|---:|
| 5 | 64.31 | 63.24 | 66.34 | 69.86 | 11.20 [8.84, 13.70] |
| 10 | 66.06 | 65.74 | 67.59 | 73.94 | 7.13 [5.32, 9.07] |
| 20 | 65.88 | 65.19 | 68.01 | 75.32 | 5.74 [4.40, 7.18] |
| 40 | 65.65 | 65.14 | 67.22 | 76.48 | 4.58 [3.43, 5.79] |
| 80 | 65.56 | 65.09 | 67.64 | 76.62 | **4.44 [3.24, 5.74]** |

- **Running mean, 34 bytes.** Four sums and two counts reproduce the full-history mean of the estimated log parameters exactly.
- **Causal pair, 210 bytes.** At each overflow, keep the two trials whose predicted choices perform best under the forecast using all three available trials. The rule uses the training mean geometry during writes. It is a feasible reference with irreversible drops. We make no optimality claim.
- **Accumulated estimate, 146 bytes.** For each puck, keep eight log likelihoods for candidate mass intervals, a sum of predicted log friction and a count. The likelihoods use gripper ticks 3–10. This method approximates conditional independence of probes. Training tables and model weights are shared and excluded from persistent episode state. Computation differs across methods.
- **Two fastest by puck, 210 bytes.** Use the same likelihood decoder as the accumulated estimate with only the fastest probe per puck, or the two fastest if one puck is missing. The resulting difference tests the benefit of evidence accumulation at fixed decoder against this rule.

At 80 probes, the accumulated estimate gained **11.53 points [9.44, 13.61]** over the causal pair and **8.98 [7.22, 10.79]** over the fastest pair with the same decoder. It gained 11.06 [9.07, 13.10] over the running mean. From five to 80 probes its mean absolute mass error fell from 0.256 to 0.123 kg and success increased by 6.76 points [4.44, 9.26]. Extra probes change both duration and evidence. These are costly physical remeasurements. An estimate updated after every interaction can combine weak mass signals that two saved trials omit.

The [upper bound](length_results.md#why-the-upper-bound-applies) gives any controller the best observed launch for each request, even when the controller uses a different decoder. It applies to these deterministic outcomes and this 16-action choice. Changing the available interventions, number of attempts or task distribution changes the bound. At five probes the action ceiling alone leaves the ten-point question open.

**Five-probe check.** We [enumerated all 16 possible memories](five_bound.md) containing zero, one or two of those trials. Even with all outcomes available for choosing one memory across the five goals, the mean decoder could add at most 4.68 points [2.41, 7.08] over the compact control. The likelihood decoder could add 7.69 [5.69, 9.77]. Revealing the actual goal first raised those limits to 5.42 and 8.33 points. This more specific bound depends on the two frozen decoders and the permitted raw memories.

## Does a small sensor error erase the benefit?

The planned stress test added independent Gaussian noise with standard deviation 0.05 mm to each relative gripper displacement **before** rounding. The puck observations and physical outcomes were unchanged. Each calibration probe shared between alternatives received the same perturbation. We averaged seeds 17, 29 and 43 within each fixture.

| Estimate at 80 probes | Success | Mean absolute mass error |
|---|---:|---:|
| Clean observation and original lookup | 76.62% | 0.123 kg |
| Noisy observation and original lookup | 67.31% | 0.438 kg |
| Noise-aware lookup with rounded training traces | 72.79% | 0.246 kg |
| Noise-aware lookup with continuous training traces | 75.40% | 0.179 kg |

Noise cost the original lookup 9.31 points [7.75, 10.86]. In a **post hoc diagnostic**, we integrated the known Gaussian error over each observed bin around each continuous training trace. The adjusted estimate recovered **8.09 points [6.54, 9.65]** with unchanged persistent memory. A residual 1.22-point gap [0.65, 1.81] remained. Even with these noisy measurements the gap to perfect action choice was only 5.66 points [4.49, 6.88]. This result assumes a known synthetic noise distribution and access to high-resolution training traces. Real sensor robustness remains untested.

[Noise model](noise.md) · [Perturbed decisions](noise.json) · [Independent recomputation](noise_checks.json)

## Independence and checks

The [protocol](replicate.md) fixed the primary 80-probe endpoint before generating seeds 26100–26147. These 48 setups are disjoint from the 96 original training and 48 original development setups. We retained every setup, including five whose first five probes cover just one puck. All uncertainty estimates use 20,000 paired bootstrap draws of whole setups at seed 191223, conditional on the original training data and fitted models. The five goals, nine physical alternatives, nested prefixes and noise draws do not multiply the independent sample size. Reserved confirmation families remain unused.

The [physical audit](replication_audit.md) checked all 34,560 joint goal labels. Of 6,912 joint launches, 5,753 had puck contact. All 8,035 successful goal labels required a collision. No joint branch violated table limits or showed the gripper touching the far puck. Two of 11,520 long calibration probes crossed a forward center limit without falling. Six of 432 streams include such a probe. The separate original-style calibration bank had four exits among 2,304 trials. No data were excluded.

The [decision checks](replicate_checks.json) covered 97,200 decisions and 187 intervals. The [noise checks](noise_checks.json) separately reproduced 129,600 decisions and 200 intervals using independent likelihood calculations. These checks reuse the same physical evidence.
