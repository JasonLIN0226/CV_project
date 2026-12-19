# Does per-step feedback help a robot remember what to restore?

On five held-out AI2-THOR kitchens, per-step feedback produced no clear gain in restoration success over final-only feedback. The failure differed by task. For cabinets and drawers, the selector preserved as many distinct fixture sites as two frames could cover, but the RGB reader often misinterpreted a useful view. For switches and appliances, both perception and retention limited performance.

## Matched results

The robot saw three independently configurable fixtures before learning which one to restore. A common reset erased the visible original state. The robot then chose a command to recover that fixture's original open/closed or on/off state. We used 16 training rooms, five different validation rooms, three fixed seeds and a two-frame archive. Each task had 2,304 training and 720 validation route–arrangement–request combinations per seed. The predictor forecasts whether each candidate command will physically restore the fixture. Brier score is the mean squared error of these probabilities. [Protocol](protocol.md) · [Room manifest and capture receipts](rooms.json)

| Task | Selector training | Earlier Brier ↓ | Final Brier ↓ | Restoration success ↑ | Success when a change was needed | Requested site kept |
|---|---|---:|---:|---:|---:|---:|
| Cabinet or drawer | Final query only | 0.282 | 0.283 | 63.7% | 65.1% | 66.7% |
| Cabinet or drawer | Per step | 0.286 | 0.287 | 61.7% | 64.2% | 66.7% |
| Switch or appliance | Final query only | 0.257 | 0.253 | 51.9% | 52.0% | 36.9% |
| Switch or appliance | Per step | 0.256 | 0.247 | 52.1% | 52.6% | 36.4% |

The per-step arm assigned half the weight to the terminal forecast and half to the mean earlier forecast. Both arms scored all legal deletions with the same reader and trained the same selector. Paired per-step minus final-only success was **−1.9 percentage points** on openness (95% room-bootstrap interval −4.8 to +1.1) and **+0.3 points** on switches (−2.0 to +2.5). Final Brier differences were +0.004 (−0.032 to +0.033) and −0.005 (−0.013 to +0.001). A separate comparison that integrated later deletions under the learned terminal selector's own stochastic policy gave success differences of −2.1 and 0.0 points. [All scores, intervals and controls](summary.json)

## Four diagnostic tests

| Intervention | Cabinet or drawer success | Switch or appliance success |
|---|---:|---:|
| Recent inputs only | 50.0% | 50.0% |
| Keep two distinct sites, preferring confident views | 62.0% | 53.7% |
| All views, original reader | 66.8% | 54.4% |
| Annotated view or views of the requested site | 67.0% | 53.0% |
| Same-timestamp cue from the world with the opposite state | 33.0% | 47.0% |
| Annotated cue with a reference-image calibrated reader | 85.6% | 63.3% |
| True original state supplied to the robot | 100.0% | 100.0% |

1. **Does the task require history?** Each combination of route, reset and requested fixture had eight possible original arrangements. Half required each command. All eight shared the same final recent views, and the actuator succeeded in both directions. Recent-only success was exactly 50%. Recovering the original state from memory changes an action the robot can actually execute.
2. **Do oracle cues help?** With the original reader, providing the correct site's views improved restoration by 17.0 points for openness (8.1 to 25.6) and 3.0 points for switches (0.2 to 7.2). Swapping the state in just the archived cue degraded both tasks. The raw oracle-cue Brier scores, 0.269 and 0.256, were worse than the uninformative probability 0.5, whose Brier score was 0.250. An informative cue can improve the chosen command while an overconfident probability worsens MSE.
3. **Can the world model read the cue?** At the same held-out camera pose, we flipped only the target fixture in the simulator. The RGB reader assigned the positive state a higher score in **91.1%** of open/closed pairs, yet classified both members correctly at its deployment threshold in just **33.3%**. On switches those rates fell to **60.3%** and **4.4%**. Training-room ordering was 98.6% and 78.6%. All paired 40 × 40 images differed in at least one pixel. A reader with an extra image of each pose in a known all-zero room improved per-step success from **61.7% to 73.8%** and **52.1% to 58.1%**, with the original selected frames held fixed. This isolates a reader limitation and measures the benefit of that extra calibration assumption. [Controlled view pairs](view_audit.json)
4. **Does the selector choose the oracle cue?** The request was uniform across three sites and hidden during the walkthrough. Two raw views can represent at most two designated sites to this reader. Both fitted openness selectors reached the **66.7%** site-coverage limit. On switches, per-step training reached **36.4%** and the simple coverage rule reached **66.7%**. The coverage rule also achieved higher observed switch success, although the five-room success interval includes a tie.

**A compact memory changes the comparison.** The full reader averages view probabilities by known site. Three float32 sums and three one-byte counts implement exactly that computation as images arrive, using 15 bytes of episode memory. The streaming implementation reproduced the full reader's forecasts at every evaluated clock and its restoration success on both tasks. A strong frame selector is unnecessary for this particular reader when the memory representation can store site summaries. The reader's visual generalization still limits that map. [Streaming implementation](../../scripts/train_scorer/room_feedback.py)

## Does a better reader teach a better selector?

We held the deployed calibrated reader and the selector's original inputs fixed. We then changed which reader supplied the training costs for every candidate deletion. The original selector with the calibrated readout was replayed exactly for all six fits. Every follow-up command was scored using the matching room–site–reset–command outcome already executed in the simulator. [Matched experiment](../../scripts/train_scorer/room_feedback_reprice.py) · [Per-seed predictions](calibrated_cost/)

| Per-step selector and deployment reader | Openness success | Switch success | Switch site kept |
|---|---:|---:|---:|
| Original training costs and original reader | 61.7% | 52.1% | 36.4% |
| Original training costs and calibrated reader | 73.8% | 58.1% | 36.4% |
| Calibrated training costs and calibrated reader | 75.1% | 59.6% | 45.9% |
| Two-site coverage rule and calibrated reader | 71.5% | 62.0% | 66.7% |

Changing only the readout produced the largest observed gain. Also changing the training costs added 1.3 success points on openness (95% interval −2.5 to +5.6) and 1.6 on switches (−4.6 to +7.8). Switch cue retention rose by 9.5 points (−0.4 to +21.6), leaving a 20.7-point coverage deficit relative to the rule. With calibrated training costs and the same deployed reader, final-only training achieved 75.1% on openness and 59.4% on switches. The five-room results give little reason to prefer either feedback schedule here. This follow-up is exploratory because the same rooms motivated the reader intervention. [Paired estimates](summary.json)

The largest opportunity on openness is learning a decision threshold that transfers across kitchens. On switches, the raw reader also needs to distinguish the two states more reliably. A next test would train on paired RGB views of fixture changes in additional training kitchens, deploy without a known all-zero reference image, and compare with the coverage rule and compact map in new rooms.

## Online feedback

The robot made **720 live predict–act–update trials**, 360 per task. The per-step selector stayed fixed. A six-parameter reader adapter learned from the observed restoration reward after each action. It received an average of 5.3 updates per eight-trial stream for openness and 3.1 for switches. The comparison reset the adapter for each new stream and used the same arrangements for its frozen counterpart.

The adapter changed **0 of 360** openness commands and **2 of 360** switch commands. Restoration success was unchanged in both tasks, 58.1% and 54.2% on these sampled online trials. The paired changes in Brier score were −0.0005 and +0.0005. All 718 repeated same-command outcomes agreed with their independently observed fixed-policy transitions. Eight interactions gave this adapter little opportunity to change an action. [Individual online trials](online.json)

## Physical evaluation and uncertainty

The reported dataset and deployment used the same pinned Unity build and software renderer on Torch compute nodes. Four openness layouts used a single safe viewpoint per fixture after a second one proved unreachable in at least one arrangement. All 21 layouts qualified for both tasks. The camera waypoints and visited-site identities were supplied. Ordinary open, close and toggle actions used the simulator's reach and interaction checks. These experiments measure memory during a controlled walkthrough and restoration with supplied navigation.

Across the two tasks, the simulator independently executed **120 distinct room–site–reset–command transitions** for offline policy deployment. Sixty required a state change. All reached the selected waypoint and achieved the commanded state. Policies requesting the same physical transition share its measured outcome. The 720 online trials were executed individually. Confidence intervals resample the five independent validation rooms, paired across methods, with seeds and routes treated as repeated measurements. [Physical outcomes](deployment.json) · [Execution receipt](execution.json) · [Torch launcher](../../torch/room_feedback.sbatch)
