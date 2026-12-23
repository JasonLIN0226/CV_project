# Paper results and saved actors

Each of five training conditions has three independent fits (17, 29, 43 paired with actor seeds 113, 127, 149). The same cued-turn actor serves both history lengths. The four tasks and all controls are indexed in the [paper guide](../../research/README.md).

* Files ending in `-actor.npz` contain the actor-critic policies. Load one with `retention.methods.actor_critic.load(path)`. The clock and kernel maps are part of the policy. No critic is needed at deployment.
* Other NPZ files contain the paired evaluation rows. The prefixes `transfer`, `pg`, `refinement` and `prior` denote the actor-critic, the policy gradient, the centered critic with pooled landmarks, and the neural initialization. The last arm includes the additional neural training. The first two are the method's estimators. The trained policy-gradient weights are not included. The cued-turn files also include the replayed baselines.
* The manifest records digests of the exported files, original training code, source records and model checkpoints. It records each fit's training work separately from the model-selection sweep. The exporter reads the four December 20–21 study directories from the original research checkout, including the untracked fit directories. It requires PyTorch and the original assets.

From the repository root, `retention verify paper` aggregates the stored per-episode scores. Risk is a loss, while success and route accuracy are fractions. For FetchSlide use success, and for the video tasks use risk. The original reports also include paired intervals and compute accounting.

`retention replay actor-critic` uses the saved actors, the frozen planner and held-out FetchSlide outcomes. `retention refit actor-critic` trains from the training split before comparing to the archived decisions. The historical fits used PyTorch 2.5.1. Fresh fits can differ across PyTorch versions and numerical libraries. The refit command reports mismatches and returns a nonzero status if memories or commands change.

The exported video records support analysis without access to the original encoders. Generating new video predictions requires the frozen features and world models described in the paper guide.
