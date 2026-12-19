# Which acquisition claims merit a prospective test?

**Design review only.** No confirmation observations, model outputs or outcome files were consulted. No confirmation job has been launched. A result here would address forecast risk on marked PushT, where a visual signal explicitly reveals the hidden parameter. It would say little about unmarked robot dynamics or control success.

## Split availability

- The [v5b and v5c generator](../../src/bounded_memory/environments/pusht/prepare_pusht_cog_marker_v5c_data.py#L37) defines 32 evaluation families with three siblings each, seed base 2026163000. The two renderings use the same physical-family seed protocol. They cannot be counted as 64 independent draws. The [corpus registry](../../src/bounded_memory/environments/pusht/corpora.py) changes the training count to 960. The [prior study](../pusht_cog_20261124/README.md#caveats-and-next-steps) reports unused evaluation outcomes. The [encoding script](../../scripts/encode/ijepa_pusht.py) and [neutral preprocessing](../../scripts/prepare_data/acquisition_pusht.py) target training and validation only. These records support availability in principle. The physical presence, integrity and complete access history of the reserved files remain unverified. Dataset generation and structural checking are separate from scoring.
- A future evaluation requires a separate, locked extraction path for the pinned I-JEPA model, a new output directory and read-only reuse of training projections and frozen models. Never add evaluation rows to an existing training cache. Check split and seed independence, encoder identity, dataset provenance and hashes before scoring. Verify the identical scoring path on development outcomes first.
- [Motion scenes 0–1823](../motion_v2_exact_20261207/README.md#protocol) have been used for development, held-out scoring or fitting by earlier variants. [Check2](../motion_v2_stats_20261208/README.md) was also scored. Do not label these fresh. The independent LeWM controls used the development split of the same PushT task. Reusing the reserved split across analyses requires a single joint plan.

## Candidate for a narrow confirmation

Freeze the [existing two-slot A6 transfer](../acquisition_transfer_20261212/protocol.md) on v5c. The question is whether an adapter trained with access to all eligible histories, attached to a frozen recent-only world model, can use **two retained observations** to improve its final forecast. This study tests a trained system and its content dependence. A6 requires dense histories during training. It does not establish the effect of a two-slot training budget or superiority of one learning algorithm.

[Existing development differences](../acquisition_transfer_20261212/results.md) on the distractor rendering, measured as two-slot A6 minus comparator in standardized full-feature MSE, are as follows.

| Comparator | Final difference [95%] | At the earlier control [95%] |
|---|---:|---:|
| Recent A0 | −0.06523 [−0.09024, −0.04133] | +0.07325 [+0.05892, +0.08882] |
| A-empty | −0.06714 [−0.09171, −0.04313] | +0.06089 [+0.04567, +0.07715] |
| Identical model with slots masked | −0.12112 [−0.15273, −0.09112] | +0.02385 [+0.00287, +0.04434] |
| Same selected times with content from another family | −0.12902 [−0.17127, −0.09081] | −0.00423 [−0.02362, +0.01622] |

**Suggested decision rules, still requiring a lock.** Use the existing A6 terminal observed-future policy at its final iteration with seed pairs (17, 113), (29, 127), (43, 149). Keep all 32 evaluation families. Average +6 and +12 errors over 5,120 standardized coordinates, siblings and the fixed seed pairs inside each family. Use greedy streaming with four recent frames and two slots. Report per-seed means and 20,000 simultaneous paired family draws with a fixed resampling seed. Do not change choices after inspecting outcomes.

1. For a meaningful terminal improvement, predeclare 5% relative reduction against each of A0 and A-empty. This proposed practical threshold requires more than a directionally favorable contrast. It is a forecast-level convention, with no implied utility threshold for control. Require the upper 95% percentile bound of the mean paired difference $L_{A6,2} - 0.95 L_{reference}$ to be negative against both.
2. For a content-use claim, additionally require upper bounds below zero against masking and age-matched incorrect content, keeping the chosen indices fixed. Prefer both alternative siblings averaged within each family as the incorrect-content intervention. It preserves actions and avoids shared donors across families. Establish the new intervention on development trajectories before lock. Retain the original cross-family stress test as a secondary diagnostic, with explicit accounting for repeated donors.
3. Require every component for the joint claim. Report failed and inconclusive tests individually. Use the earlier query at −20 as a required adverse-effect readout. A claim of preservation would additionally require the upper bound of $L_{A6,2}-1.05 L_{A0}$ there to be nonpositive. The development penalty is about 9.8% on v5c, so a broad improvement claim lacks support even if the final query improves.
4. Freeze the full comparison panel and resource accounting before access. Include random, FIFO, maximum distance, full history, and the matched trained imitation policy. The [matched target comparison](../acquisition_imitation_20261212_matched/results.md) gives −0.00606 [−0.01974, +0.00739] against imitation on v5c. A comparison to fixed rules cannot establish learned-policy superiority. Results on clean v5b are secondary and paired by the underlying family.

## Hold the other claims

The terminal and mixed training crossover needs its full neutral development grid, paired combined-loss evidence and consistent seed behavior before a prospective optimization claim can be specified. In the existing A6 transfer, the earlier penalty rules out assuming a benefit on mixed queries. The [independent LeWM result](../independent_lewm_20261212/acquisition.md) does not establish a benefit over A-empty. Its distractor preflight failed. [Motion acquisition](../acquisition_motion_20261212/README.md) worsened decoded position against the recent-only model. [Coadaptation](acquisition.md) did not improve terminal risk relative to training on fixed histories. None currently supports broad confirmation of generality, superiority over trained selectors or decision success.
