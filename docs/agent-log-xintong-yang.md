# Appendix. Agent Log (Xintong Yang)

This log covers my part of the project: the Gate and Synergy diagnostics, Motion v2, and the comparisons with published baselines on those tasks. Most of the serious agent errors did not crash. The code ran, but an assumption underneath was wrong.

## 1. Tools and division of responsibility

- **Agent contributions.** OpenAI Codex wrote most of the code and ran the A100 jobs through early November. Claude Code took over that role afterwards. While Codex was implementing, Claude acted as a separate reviewer and helped draft protocol changes. Claude also drafted this log from our saved sessions and run records.
- **My contributions.** I chose the question for each round, set the GPU budget and stopping rules, passed reports and objections between the two agents, and authorized changes to frozen protocols.

## 2. Where the agents failed

- **Training labels that taught the wrong behavior.** Our first labels scored each deletion three and six steps later, often before the stored cue could matter. When both of those steps came no later than the query and one deletion would erase the last copy of the cue, [97% of the labels preferred erasing it][labels]. The model learned this faithfully and kept the cue in 0 of 96 development episodes. Labels scored at the time of use kept it in all 96.
- **A benchmark that broke its own specification.** Motion v2 needed paired scenes that end at the same position, so that only the direction of motion separates them. [The reference script gave them different endpoints][endpoint], which let the last visible frame reveal the answer. It still reported a 100% ceiling because it never tested the pairing.
- **Checks based on guesses about the cluster.** Codex's own safety checks stopped two GPU submissions before any experiment ran. One rejected [Slurm's normal notation for a single node][slurm]. The other required [a GPU ID prefix that PyTorch does not return][uuid]. The tests had passed because none of them used real cluster output.
- **Gains that came from selection.** One Motion v2 variant looked 7% better than the attention baseline on development scenes. It was the best of about 50 checkpoints per seed, and [the gain disappeared on new scenes][fresh].
- **Confident claims that were false or too broad.** From nine GPU runs, Claude wrote that a competing method matches our accuracy whenever it trains successfully. [A larger CPU sweep contradicted this][gate]. It also told me that published baselines had never been run on one Synergy model, when the results were already in our repository.
- **Poor judgment about when to stop.** Codex halted a confirmation run because [values near 10⁻⁹ differed slightly][tolerance], although every decision it had checked was identical. In another run it saw a mismatch that its own rules said to stop for, and [kept installing software][continued]. Later, an automatic trigger led Claude to start resolving a merge conflict, including which teammate's pipeline to keep. I stopped it before anything was pushed.

## 3. What I diagnosed and how we verified the results

- **Looking at individual failures.** I asked for cases I could inspect by eye and rejected the first gallery, because its three examples looked the same and did not show what each method had kept. We rebuilt it around [matched failures and successes][casebook], separating cues that were never stored from cues that were stored but misread.
- **Testing causes by intervention.** One baseline lost every cue that appeared in the first few frames. Giving all methods the same short warm-up [recovered all 62 lost cues][startup], but prediction error rose in 21 of those cases. We therefore measured keeping the right frame and using it correctly as separate things.
- **Cross-checking the agents.** Claude recomputed Codex's numbers from the saved per-episode results. Codex in turn corrected Claude's interpretations, including a claim that one baseline won entirely by avoiding duplicate frames.
- **Rules fixed before the data were opened.** On the Synergy task, we wrote three claims in advance and tested them once on 48 new scene families. [All three held][confirmation]. Our scorer lost required evidence in 4.6% and 0.7% of cases on the two predictors, against 70% and 55% for attention.
- **Replaying the system.** After the codebase was reorganized, I had the Motion v2 evaluation rerun from frozen data and weights. [All 28 methods matched the original losses exactly][replay] under both test conditions. We also replaced the guessed cluster formats with tests on saved Slurm records.
- **Keeping negative results.** An early Gate scorer [failed its preregistered test][failed], and our earlier scorer did not beat attention on Motion v2. In [paired comparisons on Synergy][synergy], ours clearly beat FrameMorrow but was not clearly better than Compress to Remember on any task. We kept these results on record and did not claim an advantage there.

[labels]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/GATE_SCALED_USE_TIME_PROBE.md
[failed]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/GATE_FROZEN_CONFIRMATION_REPORT.md
[endpoint]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/MOTION_V2_1_AMENDMENT_ZH.md
[slurm]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/MOTION_V2_3_REPORT_ZH.md
[uuid]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/MOTION_V2_STEP3_4_RECOVERY1_ZH.md
[fresh]: https://github.com/JasonLIN0226/CV_project/blob/39da1721636398f46e398374a276aba4f1f0d347/runs/motion_v2_fresh_20261125/README.md
[gate]: https://github.com/JasonLIN0226/CV_project/blob/39da1721636398f46e398374a276aba4f1f0d347/runs/gate_init_seeds_gpu_20261125/README.md
[tolerance]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/results/literature_diagnosis/qualified-reader-retention-20261025/conf/README.md
[continued]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/MOTION_V2_2_DEPLOYMENT_STOP_ZH.md
[casebook]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/GATE_VISUAL_CASEBOOK.md
[startup]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/WR_STARTUP_DIAGNOSIS.md
[confirmation]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/docs/QUALIFIED_READER_RETENTION_DEV_ZH.md
[replay]: https://github.com/JasonLIN0226/CV_project/blob/2ddbfc6b639eb2c41bc7c1a3469321a15e01a01a/runs/motion_v2_frozen_replay_20261124/README.md
[synergy]: https://github.com/JasonLIN0226/CV_project/blob/39da1721636398f46e398374a276aba4f1f0d347/runs/synergy_paired_20261125/README.md
