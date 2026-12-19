# Frozen learned controls under longer PushT delays

This is an exploratory development comparison. Native findings in the [learned-control study](../acquisition_learned_20261213/protocol.md) and earlier results for some [stationary holds](hold_plan.md) were known. This plan precedes replay of the learned targets and PaFu-KV controls on longer streams by this analysis. No new training, tuning or confirmation data.

## Conditions

Use all 32 original development families, each with three siblings and three fitted reader and selector pairs (17,113), (29,127) and (43,149). Retain v5b and v5c at native length and after 64 or 192 extra stationary decisions. On v5c also use the [changing distractors](changes_plan.md) at both delays. Compare the same pushes at the same final query, with identical final recent observations, action plans and future targets. Require the existing simulator, mapping, encoder and projection checks to pass.

Restore all nine learned controls from their original hashed checkpoints. Use the six combinations of initial selector (random, terminal-supervised, mixed-supervised) and query weights (terminal, mixed) trained by exact DP to imitate the full-prefix forecast. Include the random-start mixed observed-future DP control. The two visual PaFu-KV adaptations retain their own trained heads and tie rules. One scores an image once on arrival and retains two additional float32 scores. The other rescores the three candidates at each overflow and uses ages. Both trained from a separate attention teacher. The teacher is absent at test time. These are project adaptations, including an L2M-style output target, without a native diffusion, feature-matching or KV-cache comparison.

Also include the original hold panel of recent-only, FIFO, visual diversity, two privileged marker-pair diagnostics, the supervised start, continued supervision, exact and table-based sampled controls. Keep the warm and cold continuation arms distinct. Each sparse stage requires the full six-fit grid per included method. Stage cpu adds the CPU four-path random start. Stage paired adds the CPU four-path supervised start. Stage all also includes the H200 four-path mixed start and both 16-path sparse starts.

## Comparisons

Use the same frozen A6 recent predictor, full-history-trained adapter restricted to two slots, four recent observations, ordinary feature projection and final planned actions. Only the two historical slots vary across learned policies. Restore original causal selector inputs and greedy irreversible decisions. Check every native terminal pair against the archived method and every terminal mean against its original observed-future score within absolute tolerance 0.00005. Require archived alignment of rows, reader, seed, basis, targets, training digests, data order and matched starting weights. Stop on a failed check. Record exact checkpoint hashes. Verify that canonical and archived PaFu implementations agree on native selection.

The focal comparison uses changing distractors with 192 extra decisions. Contrast each random-start sparse selector with random-start mixed full-prefix imitation. For the supervised-start sparse selectors use mixed-supervised mixed imitation. In both comparisons the optimization estimator also changes. CPU comparisons additionally differ from the H200 controls in hardware and numerical implementation. Use exact observed-future DP versus exact full-prefix imitation from the same random initialization to isolate supervision. Also show the corresponding mixed-supervised pair, whose initialization already used observed outcomes. Compare all sparse arms against both PaFu variants without assuming matching architecture, input channels, training compute or starting weights.

Report terminal standardized feature MSE at +6 and +12 and their mean, plus retention of at least one marked frame. A lower paired MSE difference favors the first method. A higher hit-rate difference favors its marker retention. Also report changes relative to native length and changing minus stationary at the same delay. The machine-readable output includes all arm and condition cells, per-fit observations, paired family means and contrasts. Average three siblings and three fitted seeds per family before the shared 20,000 paired bootstrap draws at seed 65433. Use 95% percentile intervals conditional on the fits with no multiplicity correction. Do not select a best control after inspecting the outcomes. No claim about physical success, fresh families or native published systems follows from this analysis.

## Reproduction

From the project root run the following after the selected stage and both sets of intervention assets are complete. Substitute paired or all as appropriate. Each stage produces distinct JSON and Markdown files.

~~~sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_baselines.py --stage cpu
~~~
