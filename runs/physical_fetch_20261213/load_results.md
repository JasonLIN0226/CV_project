# A measured drift helps most when predicting the same command

**History helps this robot, but adaptive retention still falls short of the ten-point criterion.** These are development experiments on a modified FetchSlide-v4. The terminal choice is a physical launch. A small empirical model estimates its success probabilities. We did not fit a selector to these outcomes or test a pretrained video model.

## Physical action value

Each of 48 held-out development resets includes all combinations of three tracks, three insert positions and 15 goals. The compared actions share the same initial state and last four observations. The controller receives the speed and quantized displacement of eight calibration launches in random order. The puck is repositioned at the fixture before each launch. [Physics protocol](load.md) · [Replay](load_audit.md) · [Original results](load_controls.json).

| Information granted to the decision maker | Gain in success on the 16-action menu | Cases with no shared optimum |
|---|---:|---:|
| Insert given track | 8.40 pp | 24.63% |
| Track given insert | 25.97 pp | 66.9% |
| Both unknown properties together | 31.62 pp | 91.0% |

These are exact value differences for the empirical matched alternatives with uniform weights. The last two quantities in the first two rows condition on different information. They do not add. An action selected for the whole matched family using outcome frequencies scored 47.52%. Selecting separately for each true state scored 79.14%. The fitted recent-only rule scored 26.31%. It applies a common prior from other fixtures. Its gap to history can include poor estimation, especially under distribution shift.

## Why adding a measurement hurt

The original estimator treated every observed sign of lateral drift as evidence about a training profile, then used that profile to forecast **every** speed. A given profile can drift in different directions at different impacts. The [follow-up model](local_evidence.md) uses a training histogram for the exact measured bin on a repeated command. The sign can affect that forecast only. For other speeds, it uses longitudinal evidence. A repeated command at the restored fixture is an unusually favorable setting for this change. It cannot establish transfer to unseen actions.

| Full-history success | Axial bins only | Axial bins and sign | Paired effect of sign, pp [95%] |
|---|---:|---:|---:|
| Original global weighting | 65.32% | 64.14% | −1.19 [−2.02, −0.37] |
| Exact-bin forecast for measured commands | 66.87% | 67.84% | +0.97 [+0.43, +1.53] |

At fixed inputs, switching from the first row to the second raised success by **3.70 pp [2.65, 4.77]** with both channels. The intervention changed both how the bin is enforced and where side information is used. On already measured commands the Brier loss fell from 0.0500 to 0.0276. For new commands it changed from 0.0634 to 0.0622. The isolated effect of adding sign on the new model's **two-record** reference was just +0.02 pp [−0.69, +0.69]. Most of the full-history improvement did not survive the memory bottleneck. [All estimates and decisions](local_evidence.json).

## Which controls matter?

The initial eight-probe result was 62.96% for the original causal pair versus 56.00% for two central speeds. A two-byte GRU achieved 60.61%. A [two-regime estimate](summary_results.md) with its own decoder reached 60.91%, reducing the lead to **2.05 pp [0.46, 3.72]**. With the same original frozen model, ranking calibrated individual successes reduced the lead to 3.75 pp.

After the change to local evidence, a two-byte coverage rule retains the pair of tested commands that offers the largest mean predicted gains across targets over the training prior. The causal projection evaluates all candidate decisions under its current three observations, then keeps the pair preserving the highest expected success. Both are irreversible, receive the same observation bytes and share the late goal. Neither claims globally optimal writes. At eight probes projection reached 65.49%, coverage 62.04%, a gap of 3.46 pp [2.19, 4.75]. The [budget check](capacity_report.md) varied capacity from one to eight records. Its largest gap was 4.34 points. With 4, 8 and 16 probes at a fixed two-record budget, leads over coverage were 1.87, 3.46 and 4.69 points.

A separate [feedback experiment](servo_results.md) changed the allowed command sequences to include an immediate adjustment after seven ticks. Within that new menu, observing the motion increased success by 6.59 pp [3.38, 9.77] to 36.60%. At the adjustment, the puck had traveled only 11–19 mm. The next surface began at 155 mm. Report this separately from the fixed release menu. Even the best calibrated model in this study has yet to face a general closed-loop controller.

## Fresh matched resets and unfamiliar materials

[Protocol](transfer.md) · [Physical records](transfer_banks.json) · [Scores, intervals and actions](transfer_results.json). The modified middle patch was the only change within each of 48 fresh setups. These are further development data. The same fitted forecasts, original sensor bins and three GRUs trained on 96 other resets were applied throughout.

| Middle patch | Perfect state gain, pp | Recent | Full | Causal pair | Coverage | GRU | Pair − GRU, pp [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| In range | 31.51 | 27.62 | 68.84 | 67.64 | 63.06 | 64.57 | +3.07 [1.69, 4.51] |
| Smoother | 26.82 | 12.81 | 60.82 | 57.16 | 54.04 | 54.70 | +2.46 [0.55, 4.40] |
| Rougher | 8.36 | 11.27 | 36.28 | 33.63 | 31.81 | 36.39 | −2.77 [−4.63, −0.83] |

On the rough patch the full model beat the fitted recent prior by 25.01 points, but even perfect state knowledge offered only 8.36 points over a common action fitted separately inside each matched family. The latter uses outcome data. This discrepancy warns against interpreting a large fitted gap as pure value of memory. The rough patch misses F1 and none of the three passes E3. Paired intervals use 20,000 draws over whole setups, keeping all physical alternatives, goals, conditions and fitted seeds together. The intervals condition on these fits and do not correct for exploratory comparisons.
