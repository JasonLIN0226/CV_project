# Feedback after a light tap improves FetchSlide success by 6.59 points

**The controller benefited from watching the puck during the final push.** The robot launched at amplitude 0.30 for seven ticks, read the last four puck positions and chose one of 16 continuation speeds. It reached 36.60% success against 30.02% when it chose the continuation before tapping. The paired difference was **+6.59 points [3.38, 9.77]**. This tested the [mass and friction variant](load.md) on development resets, with no calibration history. It does not qualify the task for a memory-selector comparison.

[Plan](servo.md) · [Frozen comparison](servo_protocol.md) · [Reproduction](servo_reproduction.md) · [Results](servo_results.json) · [Verification](servo_verification.json)

| Controller | Success | Mean final error | Mean sum of squared commands |
|---|---:|---:|---:|
| One speed chosen by goal, original menu | 26.31% | 84.5 mm | 2.89 |
| Tap and predetermined suffix, goal only | 30.02% | 75.5 mm | 2.26 |
| Tap and predetermined suffix from initial positions | 29.48% | 77.9 mm | 2.16 |
| Feedback with 0.1 mm rounding and relative pose | 35.25% | 77.9 mm | 2.07 |
| **Feedback from three observed puck displacements** | **36.60%** | **76.0 mm** | **2.06** |
| Privileged best continuation after this tap | 72.98% | — | — |
| Privileged best original speed | 79.14% | — | — |

### Which gains came from feedback?

Against the original constant-speed approach the improvement was +10.29 points [7.30, 13.30]. Simply allowing a tap and precommitted second speed gained 3.70 points [2.41, 5.05]. Allowing live feedback under that same action menu added the other 6.59 points. The gain over a precommit that also saw the initial poses was 7.13 points [4.46, 9.77]. Rounding positions and adding the final relative arm pose retained a 5.23-point advantage [2.30, 8.15] over the goal-only tap control.

The likelihood of hitting the target and the mean error told different stories. In 6,480 paired goal decisions, feedback rescued 1,144 failures and lost 717 successes. The [descriptive difference in mean distance](servo_sensitivity.json) was +0.49 mm [−3.43, 4.33] versus the precommitted suffix. The fitted rule maximized success inside a 50 mm radius. There was no clear improvement in mean terminal distance.

### Why a single adjustment has limits

The controller changed its chosen speed across matched siblings in 718 of 720 reset and goal combinations. At the adjustment tick the puck had travelled only 11.0–19.1 mm. The first surface boundary was 155 mm away from the start. The robot thus received evidence about the initial interaction before encountering either later, independently sampled surface. Earlier [calibration-based controls](load_audit.md) achieved substantially higher success, but they had eight earlier trials and used a different launch menu. This gap cannot measure the isolated effect of memory.

All 432 matched development siblings used 26 commands, at most two amplitude changes and at most 4.35 total positive drive for the tap variants against the 4.45 limit. No scored policy left the table. The controller read no simulator velocity, mass, friction, family identifier or outcome. Its final action index costs four bits. The four current poses and public clock are free, and it stores no historical observations during calibration. The comparison allows a separate mid-shot decision. It leaves open the value of further feedback or different motion primitives.

### Checks

The study selected the controller using 96 training resets and scored it on 48 separate development resets, with nine physical variants and 15 goals per reset. Intervals used 20,000 paired resamples of whole resets. They condition on the selected controller. Each of the 432 live feedback executions reproduced the corresponding enumerated motion exactly. The independent audit recomputed 207,360 outcome labels and 25 estimates with intervals. Development used 7,344 shots, 190,944 commands and 56.7 seconds locally. The main lookup took about 0.30 ms per feedback decision averaged across live replays. Training pilot and continuation data required 20,304 additional shots.
