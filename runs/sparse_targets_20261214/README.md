# What changes when the selector learns from outcomes instead of a full-prefix forecast?

**Full-prefix imitation wins the primary comparison.** With a supervised start, imitation gave lower final MSE in all three 16-path fits. With random initialization, observed-future training did better when the delay included changing distractors. The strongest absolute result here is supervised initialization followed by sampled imitation. The smaller CPU experiment leaves the target ranking unresolved.

![Paired effects of the target at two initializations and cue retention during the same physical wait](targets.png)

[Plan](protocol.md) · [All fits and costs](scores.md) · [Matched delay and seed checks](interactions.md) · [Content checks](content.md) · [Reproduction](reproduction.md) · [Original study](../acquisition_sparse_20261214/README.md)

## Paired 16-path results

The primary endpoint is the last query after 192 extra decisions with changing distractors. The gap is observed minus imitation. Lower MSE is better. Each pair of runs starts from identical weights. The 95% intervals resample 32 development families, conditional on the three fitted seeds.

| Start | Observed | Imitation | Gap [95%] | Cue retained, observed / imitation |
|---|---:|---:|---:|---:|
| Supervised, primary | 0.48777 | **0.47074** | +0.01703 [+0.00204, +0.03164] | 97.2% / 96.5% |
| Random, secondary | **0.50197** | 0.52275 | −0.02078 [−0.04254, −0.00057] | 93.1% / 79.5% |

The direct [difference in gaps](interactions.md) is +0.03781 [+0.01116, +0.06559]. The supervised comparison includes prior dense training in both arms. The observed-future policy trained from scratch still has higher mean error than either supervised-start policy. One seed pair contributes most of the random-start gain. Omitting that fit reduces the advantage from 0.02078 to 0.00539. The direction survives leaving out any single fit. The family intervals do not quantify uncertainty over new fits.

**Why does the ranking change?** The [static and changing simulations](../acquisition_sparse_20261214/changes_replay.md) match physical trajectories, clocks, recent images, controls and scored futures. From random weights, the gap on the static wait was −0.00040. Replacing stationary distractors with changing ones moved it by −0.02038 [−0.03961, −0.00423]. Observed training retained the cue at 93.1% in both conditions. Imitation fell from 93.8% to 79.5%. The relative change in retention was +14.2 points [8.0, 21.2]. The error for differences among physical alternatives accounts for 0.01890 of the 0.02078 gap. This associates robustness with cue survival. It does not identify a particular gradient mechanism.

**After supervision, the exact observation matters.** The policies both kept a cue in 94.4% of cases but agreed on the whole pair only 8.3% of the time. On the 266 of 288 cases where each kept exactly one marked observation, exchanging marked frames while averaging over both choices of companion accounts for 0.01546 [0.00048, 0.03053] of the conditional MSE difference. The companion contributes another 0.00314 [0.00070, 0.00565]. This [crossed intervention](slots.md) uses retrospective access. It suggests a reason that cue survival alone misses the advantage. Imitation also wins on unextended final error, while the native mixed objective remains inconclusive.

**The objectives share the same RL algorithm.** The comparison isolates the training target within sampled on-policy memory training. It does not estimate an RL-versus-supervision effect. The imitation target uses the full prefix at training time. No selector needs the full prefix at deployment. Only observed-future training dispenses with full-prefix forecasts for the selector training signal.

## The controlled change

Both selectors train by sampling irreversible deletions from their own current probabilities on the same offline PushT v5c histories. A frozen A6 world model receives two retained observations, four recent observations and the action plan. Each selector receives projected images, ages and causal action inputs. The only changed training signal is the target of the forecast loss.

- **Observed outcomes** use the measured future features. The selector needs no full-prefix reference predictions. The frozen adapter was originally trained with full histories.
- **Imitation** uses the same world model's forecast given the entire observable prefix at that clock. This is the output-matching component of an L2M-style baseline. It omits auxiliary losses and changes the estimator to the same sampled policy gradient as the outcome arm.

Both objectives average +6 and +12 squared errors, put half the weight on the last query and split the other half among earlier queries. Later losses affect all earlier decisions. In each fit, 2,880 episodes, 30 passes, 1,350 updates, training order, initial weights, path count and random seeds match. The final policy is greedy. The supervised starts inherit a previous dense initialization. Only random starts avoid that stage entirely. Imitation caches an extra 138,393 unpruned forecasts per fit. Logical visits match. The number of distinct forecasts differs because policies visit different states.

## Four-path CPU sensitivity

The [four-path fits](cpu.md) use a different training device and random number implementation. They cannot isolate the effect of path count. In these [supervised-start runs](cpu_content.md), both retained a marked frame in 95.1% of cases even though their exact memory pairs agreed only 6.6% of the time.

With 192 extra steps of visual interference the supervised-start observed arm scores 0.47801 against 0.48340 for imitation. The paired difference is **−0.00539 [−0.02163, +0.01103]**. From scratch it is −0.00422 [−0.02330, +0.01598]. Neither comparison establishes superiority or equivalence. The added images change during a stationary wait. The original pushes, plans and target images remain matched. The 237–243 decisions test retention at deployment. Training histories contain 45–51 decisions.

**Do they save the same information?** In 260 of 288 episode and fit combinations both supervised-start policies saved exactly one marked frame. On those cases they chose the same marked frame 71.2% of the time and the same companion only 10.4% of the time. Exchanging the companion with the marked frame fixed had a mean contribution of +0.00053 [−0.00425, +0.00487] to the outcome-minus-imitation gap. The analogous marked-frame contribution was −0.00281 [−0.01939, +0.01395]. These retrospective interventions are conditional on both policies having saved one frame of each kind.

**Do they use it?** Replacing visual contents at the selected timestamps by the other physical alternatives from the same family raised final error by 0.30730 for observed training and 0.30483 for imitation. The effect comes predominantly from getting the differences among alternatives wrong. The reference model with the adapter masked scored 0.61737. Either selector improves on it. These content interventions test whether the world model uses the evidence. They cannot establish a unique learning advantage.

**Why does the target matter even when averages are close?** For the supervised start, the full-prefix and actual-future losses ranked the two deployed pairs oppositely on 36.8% of non-ties. Imitation was closer to the full forecast by 0.00919 on average. The full forecast's residual contributed −0.01458 to the observed-minus-imitation gap. These terms nearly cancel. A realized future can disagree with the conditional mean, so empirical reversals alone do not refute the conditional-mean result.

Intervals use 20,000 paired resamples of the 32 development families. All three siblings and the three fixed fitted seeds stay together. The archived outcome-arm results were known. This is exploratory evidence about prediction under the logged action plans. It does not establish a benefit for executed decisions or a new benchmark record.
