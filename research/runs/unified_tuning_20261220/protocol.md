# Shared policy tuning across four tasks

The original [four-task configuration](../unified_retention_20261220/protocol.md) remains intact. We saw the exploratory Motion and FetchSlide outcomes before choosing this search. This is a development study. The selector must work under one configuration, with different learned weights for each environment. We will not select a different winner in each environment.

## What varies

We cross three factors for eight settings. Candidates share the same training episodes, minibatch order, random uniforms for sampling, initialization, 128 hidden units, parameter count, 16 paths, 30 epochs, clipping, two slots and greedy inference. The default is the first choice in each row.

| Factor | Default | Alternative | Question |
|---|---|---|---|
| AdamW learning rate | 0.001 | 0.0005 | Does a smaller step reduce premature convergence? |
| Exploration | None beyond softmax | 6% uniform probability mass at epoch 1, linearly reduced to zero by epoch 30 | Does continued exploration maintain useful differences between sampled paths? |
| Pool features | Concatenate candidate embedding z and pool mean m | Concatenate z and m + z times m, with elementwise products | Does making interactions explicit help identify complementary records? |

For exploration at epoch e, use ε = 0.06 (30 − e)/29. The policy is (1 − ε) softmax(logits) + ε/3. Both sampling and differentiation use this same distribution. At fixed e the score argument applies to this policy. Its objective varies with the schedule. Deployment and final evaluation always use ε = 0. Record the fraction of batches with nonzero gradient and count requests before and after sharing. Counting requests does not imply equal compute time. No additional persistent state, annotated labels, exhaustive memory scores or teachers are allowed.

## Selection and refitting

1. Use original training IDs only. Sort the unique group IDs, permute with NumPy default_rng(190921) separately per cell and reserve the first quarter for selector development. Keep siblings together. This reserves 128 of 512 cued-turn pairs, 128 of 512 occlusion pairs, 240 of 960 triplets per PushT condition and 12 of 48 physical fixtures. Original frozen world models may already have seen these records. This split tests the selector only.
2. Train each setting from scratch on the other three quarters with model/run seeds 17 and 29 and corresponding selector seeds 113 and 127. Use epoch 30 only. Evaluate one greedy path per reserved record. Average the prespecified loss within each group, then over groups, then over seeds. The losses are cued-turn feature MSE, occlusion position MSE, balanced PushT feature MSE, and physical failure. No cue, route, retrieval, or test metric enters selection.
3. Divide each cell's loss by its default mean. Average the two PushT ratios, then give each of the four tasks one quarter of the total weight. Choose the lowest score. Break exact ties in configuration order with the default first. Require all 80 records and consistent sources before locking selection.json. Partial summaries cannot choose the policy.
4. Refit the locked configuration on all original training records for seeds 17, 29 and 43. Keep the original evaluation splits unchanged and report pointwise paired 95% intervals conditional on fits, including differences versus the default. Reuse each cued-turn policy for both test lengths only after feature verification. The original validation split is a separate diagnostic. Report unfavorable outcomes. These previously studied splits do not support a fresh confirmation claim.

All tuning and final fits run on Torch CPU nodes. The original default clean PushT seed 17 used a GPU, so report device and avoid claims of matched wall time or identical sampling across devices. For each configuration use the same number of sampled paths and visits, and report realized forecast counts separately. The search cost is in addition to the final fits.
