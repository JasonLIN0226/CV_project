# Native-stride launch record

The [prospective v5b plan](acquisition_plan.md) precedes trained adapter results. Only every fifth camera observation enters the writer. There is no high-frequency stream. All downstream fits use neutral LeWM embeddings. No confirmation data, COG labels, marker locations or legacy reader enter fitting.

## Inputs and dependencies

[Preprocessing](../../scripts/prepare_data/independent_lewm_native.py) read the frozen validation and training settings and built separate anonymous packs for each split. It checked the action archive and the existing v5b manifest against their fixed digests. The [train receipt](native_train.json) and [validation receipt](native_validation.json) share the plan hash and include split-specific order and tensor digests. The untouched public predictor reproduced the original preflight ordinary risk 0.00554416 and first-contact risk 0.03839143 on the development pack. All three sets have terminal native index 10 or 11, leaving eight or nine eligible observations after the recent three.

| Stage | Torch ID | Artifacts |
|---|---:|---|
| Native training stream | 26370435 | 26,577 adapter-fit and 8,850 selector-fit frame encodings, 5,760 total frozen forecasts |
| Native validation stream | 26370438 | 1,173 frame encodings and 192 frozen forecasts |
| [Checks](../../scripts/train_scorer/independent_lewm_test.py) | 26370677 | Exhaustive path values and gradients, temporal masking, greedy deployment, tiny fit, empty slots and scoring |
| [Adapter and selector fit](../../scripts/train_scorer/independent_lewm.py) | 26370679 | Needs both packs and all checks |
| [Scoring](../../scripts/evaluate/independent_lewm_native.py) | 26370680 | Needs successful fit |
| [Report](../../scripts/aggregate_results/independent_lewm.py) | 26370847 | Needs successful scoring |

The first synthetic test, 26370563, caught a Motion-specific two-horizon reshape in the new adapter. Its fit and evaluation submissions 26370570 and 26370621 were cancelled by dependency. The corrected adapter outputs one 192-dimensional residual. All substantive comparisons use the same initial plan. The check includes a synthetic evaluation pass with both clocks.

Scratch artifacts use the independent_lewm_20261212/native_v1 directory under the Torch reproduction tree. Archive only development and training summaries in the project. Native weights and tensor packs are not needed for analysis if the per-episode output file is retained.
