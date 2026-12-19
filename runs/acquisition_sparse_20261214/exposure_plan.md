# Stochastic exposure to a retained marker

This is an exploratory, post-fit diagnostic for the [independent CPU cold4 arm](local.md). The plan precedes access by this analysis to any of the six development evaluations. It tests a mathematical property of the fitted selectors. It does not replay training or change a checkpoint.

## Fixed inputs and gates

Require all three CPU fits in each of v5b and v5c, with model and actor seed pairs (17,113), (29,127) and (43,149). Verify 1,350 updates, the four-path setting, initial parameter hashes, final checkpoint hashes and saved fit receipts before opening development data. Reconstruct the random initialization and load the final selector. Use the same 96 development histories per rendering, grouped into 32 families of three siblings. Verify the clock and family order, historical marker endpoints and final greedy traces. Stop on a mismatch. No confirmation data.

The selector receives only the existing projected observation, causal action and age inputs. Use the published three-frame marker timestamps solely to score visited post-deletion states. A hit means at least one marked input index remains in the two historical slots. A recent frame, distractor or replacement with an unmarked frame does not count.

## Exact policy diagnostic

For a fixed history, fitted seed and checkpoint, start with unit mass on slots (0, 1). At each clock t from 6 to the episode's final query, offer frame t − 4 and propagate mass over all three possible deletions using the softmax at temperature one. Each branch irreversibly removes one item. Sum the masses reaching the same chronological pair. Use double-precision policy arithmetic with the stored weights and existing feature function. Check normalization at every step and compare factorized logits against direct network calls on representative states. This calculation integrates over the selector only. It needs zero world-model predictions and no cost table. Exact integration refers to the categorical policy, up to floating-point arithmetic.

Score admission immediately after the last marked frame becomes eligible. Because the offers are consecutive, any earlier admission ensures a marker at that point. Report final hit probability p, final miss probability q and retention conditional on admission, per example. Compute hit and miss from their separate terminal masses and check p + q = 1. Record exact numerical zeros and values below 10⁻⁶. A numerical zero alone does not prove an impossible action.

For K independent draws **of the same history under the same fixed selector**, calculate these terms before averaging.

| Event | Probability |
|---|---:|
| No final hit | qᴷ |
| Every path hits | pᴷ |
| No variation in final marker status | pᴷ + qᴷ |
| Both hits and misses | 1 − pᴷ − qᴷ |

Use K = 4 for the fitted sampling budget. K = 16 is a hypothetical change in draw count under that same policy. Compute the mixed probability by summing the interior binomial terms to avoid cancellation. Give each sibling and fitted seed equal weight within its family, then each family equal weight. Use 20,000 paired whole-family bootstrap samples with seed 65433, keeping paired fits together and conditioning on their weights. Report means, seed means, per-example variation and final minus initial contrasts separately by rendering.

A group without a hit lacks a retained marker at the final forecast. Neither its cumulative prediction errors nor its gradients need vanish. Unmarked memories can differ, an earlier query can have seen a marker, and all-hit paths can retain different content. Mixed status alone also does not demonstrate useful credit. The snapshots describe fresh independent samples on development histories. They cannot establish what happened in a particular minibatch or how probabilities evolved during training.

## Reproduction

After all six fits, run the following from the repository root.

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_exposure.py
```

The standalone program writes `exposure.json` and `exposure.md` beside this plan. Its synthetic tests use no development data.
