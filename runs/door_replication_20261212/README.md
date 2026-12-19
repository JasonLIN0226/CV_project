# Does one feedback law still match full history?

**Full history showed no clear success advantage over fixed feedback.** Across 64 fresh trials, full history succeeded alone twice and fixed feedback alone three times. Full minus fixed was −1.56 percentage points, with a paired 95% interval of [−7.81, +4.69] and an exact two-sided McNemar p of 1.00. The two policies selected different actions on 35 trials, yet only five had different success outcomes. This limits what a better selector can demonstrate on this task. The result does not establish equivalence.

| Frozen policy | Goal reached | Mean absolute angle error (rad) | Same action as fixed |
|---|---:|---:|---:|
| Single feedback law | 54/64 | 0.01156 | 64/64 |
| Full history | 53/64 | 0.01183 | 29/64 |
| Recent inputs | 51/64 | 0.01208 | 32/64 |
| Compact response summary | 54/64 | 0.01088 | 37/64 |
| Four-slot selector | 51/64 | 0.01243 | 31/64 |

[Torch job 26418531](source_26418531.json) executed 116 distinct pulls across 64 shared prefixes. All five arms maintained bilateral contact throughout their pulls. Only the comparison of full history with fixed feedback was primary.

The [original pilot](../door_gripper_20261210/README.md) recorded 14 successes in 16 trials for both policies. The fixed action and four-slot routing weights were chosen using those same trials. This [development replication](plan.json) keeps the previously selected models and feedback laws frozen.

Each of 64 fresh source trials starts with a real simulated Panda grasp and the original two scripted probes. All five policies commit to their pull before the evaluator observes any outcomes. The simulator restores the identical post-probe state once for each distinct selected action. Policies selecting the same action share the same outcome.

The primary comparison counts trials where only full history succeeded and those where only fixed feedback succeeded. Their difference divided by 64 is the paired success advantage of full history. The report includes a paired bootstrap interval and an exact two-sided McNemar test. A wide interval spanning zero leaves the advantage unresolved. No equivalence margin was specified.

The original source distribution, initial grasp and scripted probe constrain interpretation. This check does not test distribution shift, online adaptation or transfer to new tasks. The [Torch launcher](../../torch/door_replication.sbatch) runs the [replication script](../../scripts/evaluate/door_replication.py) with the original gripper environment.
