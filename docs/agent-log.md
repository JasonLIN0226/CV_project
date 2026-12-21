# Appendix. Agent Log

The most consequential errors arose when the agent changed a methodological assumption in the implementation but retained the original claim in the report. To detect these discrepancies, we traced individual claims back to the code, experimental conditions, and data that supported them.

## 1. Tools and division of responsibility

- **Agent contributions.** We used OpenAI Codex and its subagents to inspect and implement algorithms, run experiments, analyze results, write verification scripts, and draft sections of the report. We also consulted other AI assistants for alternative interpretations of prior work.
- **Researcher contributions.** We formulated the hypotheses, specified what each comparison should hold constant, and designed controls to distinguish competing explanations. We reviewed the primary sources and determined which conclusions the evidence supported.

## 2. Recurring errors in research design and interpretation

- **Changes to the research question.** We asked how an early decision influences an outcome through later decisions. In one implementation, the agent [assumed that information retained at one step would remain available throughout][shortcut]. By tracing one example, we showed that this assumption ruled out a later decision to discard the information. We [repeated the analysis][choices] with that option available at every step.
- **Confounding.** The agent attributed a performance difference to the algorithm even though the alternatives had received different prior training. After we [matched their starting conditions][start], the evidence no longer established an advantage. In another comparison, adjusting the training schedule to cover every point at which we evaluated the model reversed the ranking.
- **Overstated novelty.** The agent presented an existing procedure as a new contribution. We compared the proposed algorithm with the procedures described in the original papers, step by step. This [identified the overlap][prior] and allowed us to specify how our decision rule differed.
- **Attribution across versions.** The agent combined the strongest result from one implementation with the computational savings of another under a single method name. We checked which version produced each result and withdrew claims that no individual version supported.
- **Reliance on conversational context.** Drafts often preserved internal terminology while omitting the assumptions needed to interpret a finding. We gave a separate agent a draft without the conversation history and asked it to flag passages that required prior knowledge of the project. We revised those passages to state the relevant assumptions and explain how the evidence supported the conclusion.

## 3. Verification of the implementation and results

- **Independent calculation.** We specified which later outcomes should contribute to an earlier decision. Codex then implemented a [reference calculation][check] that summed those contributions directly. Given identical inputs and random draws, the reference and optimized gradient estimates agreed to within four parts per million. This verified the arithmetic under the specified assumptions.
- **Computational cost.** The agent inferred scalability from a reduction in work within the training loop. We traced how the inputs were generated and found that preprocessing still required exhaustive enumeration. We limited the efficiency claim to the operation we had tested.
- **Reproducibility.** [Restoring a saved simulation state][reset] produced different outcomes for the same action. We kept the original numerical tolerance and repeated the comparison in [fresh simulator instances][fresh]. The discrepancy disappeared. We excluded the affected runs from the analysis.
- **Numerical precision.** A reporting script ranked two mathematically equal success rates because of floating-point rounding. We checked the underlying counts, corrected the comparison, and regenerated the affected reports.

[prior]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/space_pusht_20261212/README.md
[shortcut]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_feedback_20261211/README.md
[start]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/acquisition_mixed_start_20261213/README.md
[reset]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/replay.md
[choices]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_exact_dp_all_clocks/README.md
[check]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/acquisition_sparse_20261214/audit.md
[fresh]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/README.md
