# Appendix. Agent Log

**“Which version actually produced this result?”** We kept asking our AI assistant this question. As the project changed, the agent sometimes explained the latest idea using numbers from an earlier version. We learned to ask for a concrete example and a way to check it before accepting an explanation.

## 1. What we delegated and what we kept

- **Our team set the goal.** Imagine watching a video and being allowed to save just a few frames. Which ones will help you predict what happens next? We wanted a computer to learn that skill. We decided what counted as success, which comparisons were fair and which conclusions we could defend.
- **OpenAI Codex and its subagents** wrote code, ran comparisons, checked saved results and drafted the report. We also asked other AI assistants to challenge Codex’s claims. When they disagreed about what earlier researchers had done, we checked the original paper and [revised our comparison][prior].

## 2. Where the agent repeatedly went wrong

- **It quietly simplified the question.** We wanted to know how a choice affects later decisions. The agent [assumed later choices would stay fixed][shortcut] and kept describing the result as if it answered our original question.
- **It explained a win before checking for a head start.** The agent credited a new method for a better result. Once both methods [started with the same prior training][start], we could no longer tell which was better.
- **It called the work finished too early.** The agent made one step cheaper and described the whole process as more efficient. Preparing the inputs still required doing the expensive work in advance.
- **It took the output at face value.** A report declared a winner because a rounding error made equal scores look different. In another case, the agent assumed that [resetting a simulation][reset] restored the same starting conditions even though repeating the same action could give a different outcome.
- **It assumed readers knew the whole conversation.** Even the first draft of this log listed internal names and scores before explaining what went wrong. A reader needed our project history to get the point.

## 3. What we had to diagnose and how we checked it

- **Walk through one example.** We picked an early decision and asked, “If we chose differently here, what could change later?” That exposed the shortcut and led us to [let the system make each later choice][choices]. We then asked Codex to [calculate the answer a second way][check], one step at a time, using the same inputs. The two calculations agreed to within a few parts per million.
- **Try to disprove the explanation.** Saving fewer frames seemed to improve predictions. We asked whether the timing of the test explained the result. We had taught the system to predict only at the end of a video, then tested it throughout. Once we trained it at the same points where we tested it, the ranking reversed. We withdrew the claim.
- **Define what “done” means before handing off the work.** For a speedup, we learned to ask for the total time from raw inputs to final output, including preparation. For a comparison, we checked the original scores and corrected the report to show a tie. To verify the reset, we repeated the same action in a [fresh simulation][fresh] each time. It produced the same result on every repeat.
- **Trace each claim back to a saved result.** We asked which code produced each headline number. This caught cases where calling several versions “our method” made it sound as though one system had achieved all their best results.
- **Test the writing without the chat history.** We gave a separate agent only this draft and asked which phrases needed more context. It flagged “the replay discrepancy fell to zero.” Explaining what we repeated and what happened made the fix understandable without the paper.

[prior]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/space_pusht_20261212/README.md
[shortcut]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_feedback_20261211/README.md
[start]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/acquisition_mixed_start_20261213/README.md
[reset]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/replay.md
[choices]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_exact_dp_all_clocks/README.md
[check]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/acquisition_sparse_20261214/audit.md
[fresh]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/physical_friction_20261213/README.md
