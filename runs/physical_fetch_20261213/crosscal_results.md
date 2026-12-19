# Cross-speed calibration on FetchSlide

**E3 remains open.** Disjoint probe and delivery speeds made history valuable. They left little advantage for choosing two records over simpler ways to store 16 bits. Across 448 training menus the mean advantage was 1.26 percentage points. None averaged the required 10 points. Further speed tuning on this bank has little support.

## Physical decision

Each of eight independent fixtures supplies one calibration shot. After all writes, the robot receives one of five target distances and must choose a fixture and one of two delivery speeds. Neither delivery speed was probed on that fixture. Both occur on other fixtures in training. Each retained byte encodes the station, probe choice and axial distance bin. Success requires the archived 26-tick MuJoCo launch to end within 50 mm of the target without falling or exiting. This is a composition of recorded FetchSlide trials with a committed action menu. It tests transfer across speeds within a fixture. It does not evaluate interactive control, novel speeds absent from training, or standard FetchSlide benchmark performance.

The [fixed protocol](crosscal.md) uses a frozen empirical world model of success probabilities. The causal reference maximizes expected terminal performance by finite backward induction under the independent probe model. Exactness applies to this forecast objective. For example, a discarded station is assigned its prior even when the write decision was informative. The reference does not see the eventual goal, future outcomes, discarded trials or hidden physical parameters.

## Development success

| Probe → delivery IDs | Recent | Best common | Full | Causal pair | Recovery | Strongest control | Paired gain, pp [95%] |
|---|---:|---:|---:|---:|---:|---|---:|
| [8,10 → 7,11](crosscal_near_report.json) | 38.89% | 67.78% | 87.78% | 78.89% | 81.82% | Four codes 76.39% | +2.50 [−1.25, 6.81] |
| [4,14 → 7,11](crosscal_wide_report.json) | 38.89% | 67.78% | 69.03% | 62.92% | 79.72% | Goal coverage 62.36% | +0.56 [−1.67, 2.78] |
| [6,11 → 8,12](crosscal_search_report.json) | 27.78% | 63.33% | 77.22% | 71.94% | 89.33% | Individual gain 68.61% | +3.33 [1.11, 5.97] |

Recovery divides the gain over the fitted recent policy by the full-history gain over that same policy. The best common action is a stronger, retrospective bound on a policy using recent information only for each group and goal. It narrows the apparent full-history advantage to 20.00, 1.25 and 13.89 points respectively. The wide menu is especially weak on this check. The statewise optimum exceeds the common bound by 31.39, 31.39 and 34.72 points. All three pass the specified state, fitted-history and recovery checks. All three fail the control margin.

The [exploratory follow-up](crosscal_search.md) used only the 96 training families for speed selection. Of [448 menus](crosscal_search_train.json), 404 passed the preliminary screen. The third row won by minimum margin across three folds, with a 6.70-point minimum and a 7.67-point mean. Only that selected menu received the additional development comparison. The same six independent development octets appear across rows. Intervals use 20,000 paired octet resamples with all siblings, goals and fitted seeds grouped. They describe observed variation and do not adjust for choosing the comparator or reusing development families.

## Why the margin is small

- **The controls preserve useful information.** A two-bit code per fixture stores a coarse estimate of every fixture's response. It won 796 of 1,344 correlated training menu-fold comparisons. Ranking probes by their individual forecast gains won another 372. Full history averaged 7.94 points over the best screening control. Restricting it to a causal pair cost 6.68 points on average. Even full history led by ten points on just 95 menus on average across folds, and 45 in every fold.
- **Access to discarded probes offered a limited improvement.** For diagnosis, retrieve all eight probes, score all 28 possible final pairs under the full forecast before revealing the goal, and choose one pair. Actual success rises to 81.81%, 63.19% and 74.03%, or 2.92, 0.28 and 2.08 points over causal retention. The remaining losses against full history are 5.97, 5.83 and 3.19 points. This retrieval policy optimizes predicted success. It gives no upper bound on actual returns. Choosing a pair with access to actual future outcomes gives 95.28%, 88.33% and 90.69%. Those values require unavailable information.
- **Different memories often give the same outcome.** On the selected menu the causal reference and individual-gain rule kept different pairs on 72.22% of orders. They changed the launch on 43.06% of order-goal cases. Of all cases, 24.72% changed action with equal outcome, 10.83% became successes and 7.50% became failures. The net advantage over the one-step planning reference was also small at 0.28 points [−0.97, 1.11].

These findings limit the case for improving sequential credit on this independent-fixture task. They leave open whether a different world model or an environment with interactions among observations would behave differently. No selector fitting, additional simulator rollouts or confirmation cases were used.

## Audit

The [diagnostic protocol](crosscal_diagnosis.md) and [audit output](crosscal_diagnosis.json) cover all three menus. The audit rechecked 61,200 saved action scores and 317 intervals. Nine synthetic tests passed, covering disjoint speeds, fold separation, finite backups, byte accounting, and independence of the retrieval decision from outcomes. The training sweep took 14.84 seconds locally. Per-phase timings and model provenance are stored in the accompanying JSON files.
