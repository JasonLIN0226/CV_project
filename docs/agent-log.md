# Appendix. Agent Log

## 1. Tools and division of responsibility

- **Agent contributions.** We used OpenAI Codex and its subagents to inspect and implement algorithms, run experiments, analyze results, write verification scripts, work through theoretical derivations step by step, and draft sections of the report. We also consulted other AI assistants for alternative interpretations of prior work.
- **Researcher contributions.** We proposed candidate methods, formulated hypotheses, specified requirements for controlled experiments, and designed controls to distinguish competing explanations. We reviewed primary sources and drew conclusions from the evidence to determine our next steps. We also specified the theoretical framework, identified directions for analysis, and provided prior analyses to build on.

## 2. Recurring errors in research design and interpretation

- **Incorrect training objective causing train–test misalignment.** We formulate context retention as a sequential decision-making problem. Once the context is full, the selector discards one observation each time a new observation arrives. During training, the selector receives feedback from later prediction errors. The agent initially computed this feedback for early decisions under the assumption that all retained observations would remain available for subsequent predictions. This ignored the selector’s later decisions to discard them.
- **Confounding errors in experiments.** When comparing reinforcement learning algorithms for the context selector, the agent used the same pretrained world model but initialized the selectors from different supervised checkpoints. This prevented us from isolating the effect of the algorithm.
- **Overstated novelty.** The agent tended to accept our initial assessment of a proposed method without sufficiently reviewing the literature and consequently overstated its novelty.
- **Attribution across versions.** The agent combined the strongest result from one implementation with the computational savings of another under a single method name. We checked which version produced each result and withdrew claims that no individual version supported.
- **Reliance on conversational context.** Drafts often included jargon developed during our conversations without explaining it. We gave a separate agent a draft without the conversation history and asked it to flag passages that required prior knowledge of the project. We revised those passages to state the relevant assumptions and explain how the evidence supported the conclusion.

## 3. Verification of the implementation and results

- **Independent calculation.** We specified which later outcomes should contribute to an earlier decision. Codex then implemented a [reference calculation](https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/acquisition_sparse_20261214/audit.md) that summed those contributions directly. Given identical inputs and random draws, the reference and optimized gradient estimates agreed to within four parts per million. This verified the arithmetic under the specified assumptions.
- **Computational cost.** The agent inferred scalability from a reduction in work within the training loop. We traced how the inputs were generated and found that preprocessing still required exhaustive enumeration. We limited the efficiency claim to the operation we had tested.
- **Reproducibility.** [Restoring a saved simulation state](https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/replay.md) produced different outcomes for the same action. We kept the original numerical tolerance and repeated the comparison in [fresh simulator instances](https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/README.md). The discrepancy disappeared. We excluded the affected runs from the analysis.
- **Numerical precision.** A reporting script ranked two mathematically equal success rates because of floating-point rounding. We checked the underlying counts, corrected the comparison, and regenerated the affected reports.
