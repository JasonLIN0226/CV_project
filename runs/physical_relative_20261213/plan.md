# Paired relative rotation, development screen

Recorded before scoring any relative goal on 2026-12-13. This is a new joint decision on the existing two-station PushT v4 replay. No new simulator draws, selector training or confirmation data.

## Decision and information

Pair adjacent disjoint station families in the original `multi_families.json` order within each split. Keep all 64 train and 16 development family pairs. Cross all six factual exploration alternatives per station with all six at the other station. Both stations pause independently and neither can affect the other. This assumes two independent mechanisms controlled by one mirrored command, without simulating coupled bodies.

Use one of 16 shared IDs. ID i sends stored 32-clock push i to A and 15−i to B, matching opposite local lateral offsets. Neither station can be skipped. Every method has the same 16 choices, 32 clocks per station, zero corrective replans and the same fixed menu. After both prefixes close, give every planner both recent windows of four RGB-derived poses and four incoming commands and the late relative target g, uniform over −30, −15, 0, 15 and 30 degrees. Achieve absolute wrapped error |turn A − turn B − g| ≤ 4 degrees with neither station violating the original arena constraints. Also report nonzero-target success, error, violations, contacts and commanded and realized travel.

Use only observed RGB geometry and applied commands. The selector has no privileged pose, physical labels, original family indices, outcome labels, future target, future frames or contacts. A stream update can use the current and preceding observations and incoming command from the common rolling window. Each writer closes before the four final frames, and only the two bounded registers persist from the write phase. Fixed station addresses, clock and fixed candidate order are public. Charge 64 bytes combined for all persistent historical state including any priorities, RNG and metadata. The common recent windows, read-only fitted model and transient one-call computation are shared resources, reported separately. No persistent trainable state changes at deployment.

## F1

For every development geometry pair and goal, cross all 6 × 6 restored hidden configurations uniformly with matching recent inputs as verified by the original restoration receipts. Compare mean best success with a separate choice per hidden state to best mean success with one common choice. Include ties when testing for common optima. This intervention distribution is separate from the factual distribution.

On factual rows fit a shared station-level physical response model using only each training trajectory's observed branch labels for 16 actions. All input arms use 192 ExtraTrees, minimum leaf 2, all features, seeds 17/29/43. Regress the 16 vectors (sin turn, cos turn, violation). Use each training example's mean within-leaf weight across the trees as its probability in the station's predictive response distribution. The joint planner maximizes predicted success by integrating over the two independent predicted distributions exactly. Break ties with the lowest ID. Full and recent use the previous station features. The full minus recent difference compares fitted policies, without claiming to identify the Bayes information value.

Pair all contrasts by family pair and average uniformly within each pair over siblings, goals and fixed seeds. Use 20,000 paired family bootstrap draws with seed 12012 for 95% percentile intervals. Advance if matched state gain and factual fitted full minus recent both reach 15 percentage points in the mean.

## E3 early stop

If F1 passes, compare against the following affordable alternatives under the same goals and open-loop actions.

- A streaming estimate of eight float32 values per station.
- A streaming estimate of 16 float16 values per station, rounded after every write.
- A compact table of 16 predicted turns per station. At prefix closure transform the same 16-half register using a separately fitted prefix-only response model. Overwrite it with 16 float16 circular mean turns in degrees. Reserve 512 for predicted violation probability at least 0.5. Choose the feasible pair minimizing predicted angular distance. This arm needs no recent window to estimate turns and sees the goal only at decision time.
- One 24-byte timestamped observation and incoming command per station selected by fixed clocks 0, 19 or 80, FIFO, random, coverage or maximal visible movement, rotation, their product or a visual contact heuristic. Priorities need four bytes per station and reservoir RNG eight bytes per station.

Report factual perfect-information open-loop ceiling minus each control. If even this ceiling is less than 10 points above the best control, no feasible open-loop causal method can qualify on this development panel. Stop and preserve it as a control. Otherwise continue E3 with a separately predeclared shared causal and hindsight reference, recurrent and reactive controls. E3 requires at least 70% recovery and 10 points over the strongest simple control. Do not use an open-loop ceiling to judge corrective feedback. No learned selector or confirmation stage is authorized by this screen.
