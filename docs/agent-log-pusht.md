# Appendix. Agent Log (PushT with a hidden centre of gravity)

This log covers my part of the project: turning PushT into a task that needs memory, encoding it with I-JEPA, and training a PushT predictor and the deletion-cost scorer on it. The agent's costly errors were rarely crashes. Usually a dataset looked correct but leaked the answer, a result was rounded up into a stronger claim, or a script went to an environment where it had never run. Most were caught by a question I asked or a control I required, and the turns that shaped the study were my decisions.

## 1. Tools and division of responsibility

- **Agent contributions.** Claude Code (Claude Opus 5.5) worked in a terminal on the course compute cluster from 29 October to 25 November. It wrote the simulator variants, data collectors, predictor, retention pipeline, tests and job scripts, ran the experiments, and wrote the documentation. Claude also drafted this log from the saved session transcripts.
- **My contributions.** I set the goal: a PushT task in which retained history frames, and only they, reveal the dynamics, as a step toward planning. I chose which designs to build, drop or postpone, asked the questions behind the key diagnostics, and set the standards for what we claimed and shared.

## 2. Where the agent failed

- **Datasets that leaked the answer.** One version gave each class its own start pose so that all classes reached the same pose after the probe push; the first frame then [revealed the class][versions] (0.76 from the block's position in the arena). Another solved for a different push per class. It matched only [6, and later 11, of 32 families][versions], all where the push location alone gives the class away. To reduce rejected scenes, the agent also narrowed the start region, which [raised the leak from the present frames from 34% to 40%][versions].
- **Physics bugs with no visible trace.** The simulator carries a [hidden correction velocity][impl] between steps, so the block drifted 1–2 pixels without being touched, and frames that should have matched across classes differed in 19 of 64 families. The agent's first fix assumed stale contacts and made it worse (34 of 64). The cause surfaced only when the block's state was printed one physics step at a time.
- **Confident readings that were wrong.** The agent claimed that one frame from before the push, together with the present, would reveal the class. I pointed out that by the query the pusher has moved elsewhere, so the present cannot show where the push happened.
- **Claims rounded up.** The write-up said the scorer kept a marker frame in every validation episode; the true count was [287 of 288][correction]. The best pair of frames per episode was presented as an upper bound, though [no retention policy can reach it][oracle].
- **A comparison that did not hold.** In November our README put the scorer at 0.473 against 0.618 for the strongest baseline we had run. The agent had judged PaFu-KV impractical for our predictor and did not port it. A teammate's [wider comparison][baselines] later put PaFu-KV write-once at 0.459, within noise of ours. We claim no advantage on this task.
- **Environments it had never run in.** The GPU package lacked torchvision and [called `hostname`][hostname], which the GPU node did not have, and its packing scripts [pointed to the wrong directory][packer] because they were committed without ever being run. It also rebased the branch while a queued job was about to read it, and the job failed on a missing file.

## 3. What I decided, diagnosed and verified

**Decisions that set the course**

- **A reason to need memory.** In plain PushT the block stops the instant contact ends, so the current frame says everything. I chose a hidden centre of gravity with three discrete positions, and, after the agent measured that the classes' futures barely separate at +3 and +6, a prediction target of +12.
- **The right requirement.** I rejected teleporting the block after the probe push, keeping every episode one continuous physical trajectory. The agent was also spending effort keeping the recent frames identical across classes. I replaced that with what the study needs: retained history must add information the present lacks. The measured quantity became the [gap between present-only and history-plus-present][versions] (40% against 83% from exact simulator state).
- **"Chance" is not "no information".** When probes on the natural version stayed at chance, I asked whether a classifier that first reads the block's pose from the image would do better. [Decoded poses gave 59%][pose] against 33% from the present alone. The cue survived encoding but was not yet learnable from 384 labelled episodes spread over 102 different probe pushes.
- **The visual cue first.** The natural version's cue is a relation between a push and the block's response, and our scheme labels decisions only at the query with credit given near the decision time ([design doc, section 6.3][v4hard]). I set the remedy for later, DAgger-style training with the deletion cost evaluated at the target frame. First, I decided to build the version that fits the existing scheme: the centre of gravity drawn as a dot in a few early frames, with the three classes identical in every other frame. It became the testbed on which the predictor and scorer were [built and validated][run].
- **Making the cue survive compression.** I asked why the predictor compresses frames with a basis fitted on all frames. That [basis kept only about 61%][basis] of the dot's signal, so I chose to enlarge the dot. With more training data, keeping the marker frames then cut the error at +12 by [39%][predictor].
- **Removing a shortcut.** Visual diversity tied our scorer while the marker was the only unusual thing in a frame. I chose to add distractor dots. Visual diversity then [kept a marker frame in 44% of episodes, and our scorer in 287 of 288][run].
- **Auditing the headline numbers.** Our scorer matched the privileged marker reference almost exactly. My question about why exposed the overclaim in section 2, and showed that one marker frame carries nearly all the value. I then asked whether the best pair's advantage was noise. Scoring each predictor's best pairs with the other predictors showed that part of it is one predictor's luck, and the rest comes from choosing frames with the target in hand.
- **Running the GPU job by hand.** The course GPU was reachable only through a browser-based session whose container lacked the NVIDIA driver library. I traced this with the agent, unpacked the matching driver into my home directory, and ran the encoding there.

**How the results were verified**

- **Controls built into the data.** Each scene runs once per hidden class with shared actions, and frames that should match are checked to be pixel-identical. Probes on the recent frames must sit exactly at chance; this control exposed the leaks in section 2. With the larger dot, every probe not involving the marker reproduced the small-dot values exactly.
- **Physics and reproduction.** Replaying the test push from each episode's saved state reproduced the recorded run to 3×10⁻¹³ pixels. Retrained predictors reproduced earlier numbers. After the code moved into the restructured repository, a rerun reproduced the recorded baseline numbers exactly. Every transferred file was checked against its checksum.
- **Negative and unfinished results, kept.** No retention method has been trained on the natural version yet; the [reasons it is hard][v4hard] are recorded. Similarity-to-future baselines almost never keep the marker, since the future frames never contain it. All results are on the validation split, and the planning study has not been run.

[versions]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/docs/PUSHT_COG_CUE.md#7-version-history-and-results
[v4hard]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/docs/PUSHT_COG_CUE.md#63-v4-why-it-is-much-harder
[impl]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/docs/PUSHT_COG_CUE.md#8-implementation-notes
[pose]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/results/pusht_cog/v4_pose_decoding_20261108.json
[basis]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/results/pusht_cog/v5_marker_basis_20261120.json
[predictor]: https://github.com/JasonLIN0226/CV_project/blob/56cc2bc41049500cd9fbd010441719f0f69286cf/results/pusht_cog/pusht-cog-v5b-marker-r4-t960-20261120_predictor.json
[correction]: https://github.com/JasonLIN0226/CV_project/commit/9e11ddffe408ebf710c7b556e05ba1dda4e56cb7
[oracle]: https://github.com/JasonLIN0226/CV_project/commit/2e6a6f52c96accca3cb94c8338424747c0839cf5
[run]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_cog_20261124/README.md
[baselines]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/pusht_baselines_20261204/README.md
[hostname]: https://github.com/JasonLIN0226/CV_project/commit/f84880ea242e08a5dab3b4d01ed6e6f99e39e87f
[packer]: https://github.com/JasonLIN0226/CV_project/commit/0bdc09b8dd3909d7bf9e85bd08cbd8c9a96fd269
