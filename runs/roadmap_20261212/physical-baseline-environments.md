# Physical environments used by related methods

**December 13, 2026 · Benchmark selection advice.** Keep the current PushT controls. The strongest overlap for a future comparison of executed manipulation is **RMBench**, present in all five memory-focused robot world-action papers checked below. This is a targeted sample of closely related papers. It is too small and too selective to estimate adoption across all world models. No study was replaced or launched by this review.

## Which methods actually execute actions?

The first two studies are in the project's [theoretical bibliography](../../docs/budgeted-memory-world-models-theory-expanded-with-section-23.tex). Three other papers study explicit memory in robot world-action models. Each paper counts once. Follow-up benchmark variants count separately from the original.

| Memory-based robot policy | Simulation benchmarks reporting manipulation results |
|---|---|
| [RM-WAM, §IV-A](https://arxiv.org/html/2610.15305) | RMBench, LIBERO |
| [MemE-WAM](https://arxiv.org/html/2612.03426v1) | RMBench, RoboMME |
| [HiMem-WAM](https://arxiv.org/html/2606.10363) | RMBench, LIBERO, LIBERO-PLUS |
| [EM-WAM](https://arxiv.org/html/2611.35690) | RMBench, RMBench-Dynamic |
| [M²-WAM](https://arxiv.org/html/2611.33710) | RMBench, MIKASA-Robo, RoboTwin 2.0 |

RMBench occurs in 5/5 of this sample. Original LIBERO occurs in 2/5. These papers report system-level performance with different action models and training data. Their published scores cannot establish a selector advantage. A fair selector test needs one common world model, observation interface, persistent byte budget, action executor, planner, call budget and paired scene seeds. Report full-system results separately.

## Why the existing benchmarks still matter

| Role | Original evaluation and relevance |
|---|---|
| World-model planning | Both [DINO-WM](https://arxiv.org/html/2411.04983) and [LeWorldModel](https://arxiv.org/pdf/2603.19312v1) use PushT for planning. Preserve ordinary PushT as a reference. Our unmarked mass shifts, probe phases and late relative-rotation tasks are separate variants with different goals and controls. |
| Memory eviction | [SPACE, §4 and Appendix D](https://arxiv.org/html/2609.32592v1) primarily uses Assembly101 for action anticipation, with Breakfast Actions, IKEA ASM and EPIC-KITCHENS-100 transfer. Our [PushT adaptation](../space_pusht_20261212/README.md) tests forecasts on logged trajectories. The separate physical task requires executing actions. |
| Video memory management | [Learning-to-Memorize](https://arxiv.org/html/2611.01858v1) and [PaFu-KV](https://arxiv.org/html/2601.21896v3) evaluate generated video with VBench-Long. [Compress to Remember](https://arxiv.org/html/2609.36364v1) uses MBench and VBench-Long. These works provide learning targets and compression strategies. |
| Robot video prediction and real manipulation | [ReCAP](https://arxiv.org/html/2610.14583v1) includes LIBERO-90 and CALVIN for rollout quality. [WEAVER](https://arxiv.org/html/2606.13672v2) and [Mem-World](https://arxiv.org/html/2606.18960) use DROID data and separate real-world evaluations. DROID is a data source. It cannot directly supply paired simulator interventions. |
| Episodic retrieval | [Worth Remembering](https://arxiv.org/html/2606.03787) uses OC-NaVQA for question answering. Its evaluation does not substitute for manipulation success. |

## How to screen a standard task within E and F1

The [RMBench paper](https://arxiv.org/html/2603.01229) and [official RoboTwin implementation](https://github.com/RoboTwin-Platform/RMBench) distinguish five single-dependency and four multiple-dependency tasks. A useful first contrast would pair **Put Back Block** as a low-memory control with **Blocks Ranking Try** for repeated attempts. The latter is a stronger match to remembering which action sequences failed. A simple record of tried arrangements could still suffice. The paper also identifies failures of subtask transitions, so check whether the controller can carry out the correct plan if supplied with the right information.

1. Preserve the official task and success rule for any benchmark number. A modified simulator state, action menu or revealing the correct subtask yields a diagnostic result that needs its own label. Check that the same reset and command sequence reproduce the same recent inputs and outcomes before branching.
2. Follow the [physical qualification criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification). Compare recent, full history, compact streaming, recurrent and reactive controls. Test whether different hidden histories require different successful actions, including ties. Keep task-specific deployed rules as baselines and privileged information as a diagnostic.
3. Maintain the same continuation controller across memory methods. [Our paired rotation experiment](../physical_relative_20261213/README.md) found that simple correction cut the history advantage from 37.45 to 9.16 points. [The friction check](../physical_friction_20261213/diagnostic.md) found a common optimal action in 2,875 of 2,880 decisions even though many individual outcomes changed.
4. Use the existing physical tests to study unmarked mass and contact dynamics. RMBench provides a comparison on memory-dependent manipulation. It cannot by itself establish generalization to new dynamics. A roadmap priority change would require separate agreement.
