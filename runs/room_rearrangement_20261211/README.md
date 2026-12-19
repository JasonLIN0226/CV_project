# Which parts of an intact room will a robot need later?

We closed the door pilot when a fixed feedback controller matched full-history success on the 16 development pulls. The contact that exposed the hinge was scripted. This study moves the decision to an ordinary visual walkthrough, before the robot knows which details it will need. [Door results](../door_gripper_20261210/README.md)

In the 2023 two-phase Visual Room Rearrangement task, the agent explores an intact room. After objects move or fixtures open or close, it must restore the original arrangement using its saved memory. A return visit reveals the current state. The robot may need an earlier view to tell which surface held a mug or how far a drawer was open. Random changes place a limit on guessing which object will matter. View quality, overlap, coverage of several objects, and the cost of acting with missing evidence can still guide retention. [Official task, sensors and splits](https://github.com/allenai/ai2thor-rearrangement/tree/7fcf881b09ddd88be37ee87bbeea319c01e62bc4)

## Does an object-type rule give away what to remember?

The median validation episode contained 10 pickupable objects. In 380 of 1,000 episodes the benchmark recorded both an object pose change and a fixture openness change. This gives memory two kinds of information to preserve during the same walkthrough. [Manifest results](manifest.json)

We fit an object-type change frequency on 4,000 episodes in 80 training rooms, then evaluated on 1,000 episodes in 20 other rooms. For this check, a moved object translated at least 20 cm. Among the 893 episodes with a translation, the median was three moved objects. Each rule could select object identities directly from the entire reference inventory. Recall was averaged first within a room and then across rooms. The random rule is its exact expectation. The hindsight row is shown only to describe the cost of the capacity limit. [Definitions and estimator](../../scripts/evaluate/room_rearrangement_manifest.py)

| Fraction of moved objects whose reference entry was kept | 1 object | 4 objects | 8 objects |
|---|---:|---:|---:|
| Uniform selection | 9.6% | 38.6% | 76.4% |
| Training-set object-type frequency, normalized by appearances | 10.7% | 40.9% | 78.6% |
| Hindsight selection with access to the shuffle | 49.9% | 98.1% | 100% |

Knowing an object's type helped little here. A map could store many more than four entries in the bytes occupied by four camera frames. The object-count comparison establishes neither a need for learned selection nor a fair win against a map.

## Can a simple rule preserve the useful views?

The first rendered screen sampled 16 validation episodes in eight rooms. We rendered each intact room and used the published shuffled poses to identify future moves for scoring. The simulator placed the camera at eight reachable locations and four orientations per location, chosen without the shuffle labels. Of 15 later-translated objects, 12 appeared in at least 32 pixels of one original 224 × 224 image. This measures whether the archive contains visual evidence. Recognition, navigation cost and successful restoration require a separate control evaluation. [Walkthrough results](views.json) · [Evaluator](../../scripts/evaluate/room_rearrangement_views.py)

Four full-size RGB frames and their poses require 602,176 bytes. Saving all 32 views at 79 × 79 needs 599,648 bytes including poses. The budget covers the archive transferred to the second phase. During ingestion, the change rule may compare consecutive observations. A thumbnail was credited only if it retained the required number of object pixels at its stored resolution. Simulator instance masks measured the footprint. The segmentation-based coverage control also used them to identify objects while choosing frames. All other simple rules in this screen use image content, timing or random choices. [Per-episode counts and sensitivity at 16, 32 and 64 pixels](views.json)

| Archive on the initial 16 episodes | Later-moved objects visible at 32 pixels |
|---|---:|
| Last four views | 4 |
| Four largest RGB changes | 5 |
| Uniform random four, in expectation | 5.44 |
| Thumbnails of all 32 views | 6 |
| Four views chosen to cover distinct visible object instances, with perfect IDs | 12 |
| Best four with access to the future shuffle | 12 |
| All 32 full-resolution views | 12 |

The perfect-ID rule greedily drops whichever of five views leaves the most distinct pickupable objects represented. It sees no future change labels and matches full evidence at every tested pixel threshold in this small sample. This separates a perception problem from a memory-learning claim.

For the RGB comparison, we drew three different episodes per validation room using seed 271828, excluding episode indices 0 and 17 used in the pilot. A frozen COCO SSDLite detector processes each reference image independently. On each overflow the rule keeps the four views that maximize the sum, over detected categories, of the best retained confidence. Scores below 0.35 count as zero. The rule uses neither future shuffle labels nor simulator segmentation. Its COCO categories can merge several instances and omit some household items. This is a deployable four-view rule. MaSS adds spatial mapping and search. [Torchvision detector](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)

On these 60 episodes in 20 rooms, 139 objects translated. Full history showed 114 of them at the 32-pixel threshold. The RGB detector and FIFO each preserved evidence for 58. Their paired difference, expressed as a fraction of the 114 visible instances, was 0 percentage points with a 95% room-bootstrap interval of −10.1 to +11.6 points. The interval resamples 20 whole rooms with replacement 10,000 times at seed 271829, recomputing the difference divided by full-history coverage each time. [60-episode results](detector.json)

| Archive on the 60 new episodes | At least 16 pixels | At least 32 pixels | At least 64 pixels |
|---|---:|---:|---:|
| Last four views | 75 | 58 | 48 |
| Four largest RGB changes | 55 | 45 | 31 |
| Uniform random four, in expectation | 66.93 | 54.38 | 40.99 |
| Thumbnails of all 32 views | 76 | 53 | 24 |
| Four views chosen using frozen RGB detections | 74 | 58 | 36 |
| Four views chosen using perfect category visibility | 117 | 111 | 88 |
| Four views chosen using perfect instance visibility | 117 | 112 | 91 |
| Best four with access to the future shuffle | 119 | 114 | 92 |
| All 32 full-resolution views | 119 | 114 | 92 |

Four views had enough capacity to preserve all the evidence by this measure. In a follow-up on the same episodes, we replaced each true instance ID with its simulator category before applying the identical coverage rule. That cost one visible object at 32 pixels, from 112 to 111. A rule with reliable category visibility can therefore nearly saturate this test without anticipating which objects will move. The frozen RGB detector differs in label vocabulary, perception quality and confidence scoring, so this experiment cannot attribute its shortfall to a single one of them. [Paired category ablation](categories.json)

**Decision.** Keep this visibility check as a diagnostic. The research outcome is whether the agent remembers enough about a specific object's original state to restore it within the action budget. A category list can establish that a mug was seen and still give a robot too little information about where or how to place it. These runs ended at the walkthrough and supply no restoration or online-learning scores.

## What would justify training a world-model memory?

An old view earns its place if keeping it lets the robot make a better later search or placement decision. A second sharp picture of the mug can add little when the first already fixes its location. A wider view can also preserve how far the nearby drawer was open.

The published MaSS baseline already builds a 3D semantic voxel map from image segmentation and searches it to plan rearrangement. Use its perception and search as a strong reference. Compare its original map with a byte-capped version and log how much it loses to compression. [MaSS paper and implementation](https://github.com/brandontrabucco/mass)

Use a shared exploration trace first to isolate what was saved. Give every model the same egocentric RGB-D, egomotion and byte allowance, including poses, keys and recurrent state. Compare a learned selector against uniformly distributed thumbnails, a geometric coverage rule, and a compact object map built from the same detections and depth. The map tracks location, uncertainty and observed fixture state. Simulator instance IDs, true poses, changed-object lists and the untouched reference room are evaluator-only information. Give all methods the same reader, planner and forecast-call allowance, where their representations permit it. Report memory and compute costs separately.

Then let each agent act in its own instance of a paired room. Score the fraction of changed objects restored within a fixed action budget, newly disturbed objects, and actions to restoration. For the predictive measure, record the forecast of the next observable state for the **action actually taken**, before the outcome arrives. Alternative memories may share that outcome when predicting the same action. When their planners choose different actions, execute each one in its own simulator branch. Report error on object regions alongside whole-view error so unchanged walls cannot dominate the result. Match the budget for exploration, manipulations and model calls. Estimate paired uncertainty by room.

Only a measurable decision cost left by a strong sensor-based map justifies a selector/reader coadaptation study here. In that comparison, freeze both, update only the selector, update only the reader adapter, or update both. Update between episodes on each arm’s own observations after scoring. The exact old arrangement and future shuffle never serve as online labels. Compare task restoration as well as prediction error because a policy can make its observations easy to forecast by standing still.

## Reproduction

The [Torch job](../../torch/room_rearrangement.sbatch) accepts `manifest` on a CPU allocation and `views`, `detector` or `categories` on a Vulkan-capable GPU allocation. The completed Slurm jobs were 26268359, 26269141, 26269515 and 26269766 respectively. Unity rendered the walkthroughs on an RTX PRO 6000. The pinned project PyTorch build ran SSDLite on CPU. The simulator, public manifests and detector weights are cached on project scratch.
