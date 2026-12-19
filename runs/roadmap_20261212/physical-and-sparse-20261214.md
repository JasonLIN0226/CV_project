# Does learning what to keep improve robot decisions?

**The strongest supported result is about when evidence matters.** On the modified FetchPush task, two saved camera measurements beat a controller that learns the exact hidden state only after its first movement. The fitted recurrent baseline also clears that bound. We have evidence for memory before commitment. A superior learned retainer still needs a task with measurable room over the strongest competing controller.

[Research protocol](../../docs/context-retention-for-pretrained-world-models.md) · [Earlier physical screens](physical-qualification-20261214.md) · [Sampled RL implementation](../acquisition_sparse_20261214/method.md)

## Three claims and the evidence for each

| Claim | Test | Current interpretation |
|---|---|---|
| A short-context pretrained world model can use earlier information | [Public LeWM with higher-rate writes](../lewm_rate_20261214/README.md) | Recording every frame exposed distinguishing evidence in 32 of 32 development families, up from 18. A within-family swap harmed forecasts. Total MSE against the same adapter with history masked remained inconclusive. |
| Observed-future supervision beats full-prefix imitation in the same learned selector | [PushT with 192 extra interfering observations](../sparse_targets_20261214/README.md) | With 16 sampled paths, imitation wins the primary supervised-start comparison. From random weights, observed training is more robust to changing distractors. The four-path comparison is inconclusive. |
| Better retention improves physical decisions | [FetchPush](../fetch_turn_20261214/README.md), [FetchSlide](../fetch_extension_20261214/README.md), [LIBERO](../libero_extension_20261214/README.md) | Removing or corrupting history changes the success of robot actions. None of the new studies clears all three development criteria for an RL retainer comparison. |

The experiments use different world models. The public LeWM comparison scores a five-action forecast in its own 192-dimensional projection. The sampled PushT study uses a frozen model with a full-history-trained adapter and scores +6 and +12 in 5,120 standardized I-JEPA features. The robot studies use task-specific action models, alternative physical commands executed from restored states, and measured success. Numerical comparisons are valid within each study.

**Where does LeWM lose accuracy?** Swapping only the early archive with another physical alternative from the same setup raises error by 0.000383 [0.000221, 0.000577]. The [exhaustive two-slot diagnostic](../lewm_pairs_20261214/README.md) verified 370,881 pair scores. Choosing two times in hindsight, shared by all three alternatives, beats masking memory by 0.000277 [0.000066, 0.000454]. A fixed schedule selected with training data already predicts the differences between alternatives almost as well. Of the 0.000444 gap to hindsight, 0.000441 comes from the error on the setup's average forecast. Hindsight can use that very forecast error to pick a pair. The result leaves open how much a causal policy could recover.

## Does the training target have a general advantage?

![How the two targets compare under the same training algorithm](../sparse_targets_20261214/targets.png)

Both policies use sampled RL over visited memories. From the supervised start, imitating the full-prefix forecast gives lower MSE by 0.01703 [0.00204, 0.03164]. From scratch, learning from recorded futures gives lower MSE by 0.02078 [0.00057, 0.04254]. That latter advantage concentrates in one of three fitted seeds. The [post hoc interaction](../sparse_targets_20261214/interactions.md) locates it specifically in the condition where the distractors change during a stationary hold. With a static background and the same 192 extra decisions the random-start difference is inconclusive. A [content check](../sparse_targets_20261214/content.md) shows that both objectives encode information about the sibling-specific outcome.

## What happened as the tasks became harder?

| Development change | What failed or improved | Implication |
|---|---|---|
| [FetchPush with a hidden load, two faces and one chance to correct](../fetch_turn_20261214/README.md) | Two camera measurements achieved 65.09% versus 57.81% with perfect information arriving at tick six. With independent ±6 mm placement variation the pair achieved 63.07% and the GRU 64.18%. | Live feedback can arrive too late. Reselecting records helped after placement changes, yet the recurrent representation was more robust. |
| [64 interleaved writes before revealing which package to push](../fetch_turn_20261214/decision.md) | A three-byte response filter reached 64.01% versus 52.35% for its no-memory control and 63.61% for a GRU. The physical ceiling was 73.09%. | Only 9.08 points remain above this control even with perfect physics on these setups. That falls below the ten-point threshold. |
| [FetchSlide with three surfaces giving exactly the same initial tap](../fetch_extension_20261214/README.md) | Using correct earlier probes instead of an independent track improved success by 13.87 points. Retaining two fixed medium-speed probes was equally competitive at 55.93% against 55.71% for adaptive projection. | Earlier probes reveal the surface ahead. A simple domain rule recovers the information. |
| [LIBERO precision placement with a heavier plate](../libero_extension_20261214/README.md) | Hidden state information was worth 20.83 points. Observable history improved fitted success by only 6.77. Refitting the action model for heavier plates raised a fixed endpoint control from 9.38% to 31.25%. | The world model has difficulty transferring the meaning of the observations to a new load. |

![Memory requirements with and without one corrective action](../fetch_turn_20261214/capacity.png)

### Why the longer stream still fails qualification

The [exact calculation](../fetch_turn_20261214/capacity.md) permits fixture-specific controllers to know how every load responds to each command. With one correction, a causal three-bit state per package preserves 6,301 of 6,315 attainable successes across 8,640 weighted requests. Just 14 outcomes are lost to the bit restriction. Removing feedback makes that budget sufficient for perfect decisions on only four of 48 fixtures, versus 38 with feedback. This demonstrates how the action interface changes the memory requirement. It does not supply a deployment policy for unknown fixtures.

The [decision-model comparison](../fetch_turn_20261214/decision.md) keeps the fitted code fixed. Learning to predict the outcomes of the two strokes more effectively helps the filter, the recurrent controller and the empty control. Gains under better action models have to be separated from gains due to memory selection.

### How this constrains the next experiment

Keep the roadmap's 15-point history benefit, 70% causal recovery and ten-point lead over eligible controls. Under E4, a stronger test would change which earlier interactions are relevant to an irreversible decision while keeping calibration, feedback and action menus identical across methods. Measure physical headroom with the strongest compact controller first. The present results give little reason to lengthen a stationary wait or multiply independent copies of the same simple system again. This is a design implication for development, with F2, F3 and confirmation still gated.

All results here are exploratory and conditional on the tested models. Repeated commands, goals and interventions share their original physical families. We preserve that pairing in uncertainty calculations. No confirmation families were opened.
