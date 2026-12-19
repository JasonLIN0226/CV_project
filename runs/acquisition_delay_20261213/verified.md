# Training order on frozen PushT A6

**The primary test remains inconclusive.** With distractors, on the original histories, increasing the delay during training reduced mixed error by 0.00351 relative to native training and 0.00400 relative to a shuffle of the same examples. Both paired intervals include zero. The planned criterion requires beating both controls.

[Prespecified design](protocol.md) · [All nine combinations per rendering](results.md) · [Paired changes across display times](interactions.md) · [Retained observations](redundancy_9.md)

## Where order helped

| Greedy mixed error, increasing minus shuffled | Original display [95%] | Display at reset [95%] | Pairs favoring increasing, original → reset |
|---|---:|---:|---:|
| Clean | −0.01204 [−0.01664, −0.00725] | −0.01185 [−0.01638, −0.00749] | 8/9 → 6/9 |
| Distractors | −0.00400 [−0.00889, +0.00047] | −0.00934 [−0.01399, −0.00471] | 6/9 → 9/9 |

The [post hoc paired interaction](interactions.md) with distractors was −0.00534 [−0.01013, −0.00009]. The reset display increased the relative benefit of short-to-long training on average. Both conditions share the same fitted selectors. The intervention also inserts two display frames before the first eviction, changes the observations that earlier forecasts predict and lengthens the delay. This study cannot isolate the effect of each change.

On clean episodes with terminal training, increasing delay improved over native by 0.08725, but its difference from the shuffle was +0.00191 [−0.00296, +0.00788]. This distinction matters because both schedules expose the selector to shorter examples.

## Which frames filled the slots?

On the primary distractor histories, all three mixed schedules retained a marked frame about 96% of the time. Increasing training kept **two** marked frames in 57.5% of episodes compared with 77.2% for shuffled training. On clean histories the corresponding values were 7.6% and 16.0%. A single hit misses the choice of companion frame. The [count analysis](redundancy_9.md) is descriptive because the contributing subsets depend on both selectors.

## Verification

Training array 26494246 completed all 18 tasks, including task 17 on December 13. Its two dependent jobs 26494509 and 26495061 completed. Each matched task fit six policies with the same initial weights and minibatch permutations. A [second calculation on the Mac](../../scripts/aggregate_results/check_pusht_panels_20261213.py) verified the archived receipts, restored every reported mixed score from its components and recomputed all paired intervals and pass decisions from per-episode records. It also checked the native arms against available identical runs in the B2b and target studies. This verifies the saved scores and summary arithmetic. It does not independently regenerate predictions from H200 weights.

The grid shares 32 development families. All uncertainty intervals condition on the fitted seeds and use 20,000 paired family draws. Nine combinations do not create nine independent datasets. The training schedules use an engineered display intervention and only one shuffle. These outcomes assess prediction. No physical decision or reserved confirmation result follows.
