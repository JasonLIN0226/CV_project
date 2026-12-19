# Motion v2 · paired forecast replay

**Question.** Does choosing a two-frame memory by observed-future loss beat imitating full-history predictions? The same greedy selector was trained on scene pairs 0–511 with the same frozen world models and seeds 17, 29 and 43. Check2 contains 512 scene pairs (1312–1823) with two siblings each. These scenes were used in earlier analyses, so treat this as exploratory.

| Method | Mean position MSE | Both cue frames |
|---|---:|---:|
| Observed future | 0.006518 | 96.13% |
| Full-history output imitation | 0.006464 | 94.60% |
| PaFu-KV adaptation, same training scenes | 0.010796 | 25.42% |
| PaFu-KV adaptation, original training split | 0.010584 | 24.90% |
| Full history, unbounded | 0.006238 | — |

Imitation minus observed-future MSE was −0.000054 [−0.000166, +0.000046]. Errors are measured against observed positions, averaging +3 and +6. Imitation tests the output-matching part of Learning-to-Memorize. PaFu-KV uses a write-once score. These are project adaptations.

**Feedback timing.** Exact policy training with half the loss on the final query and half on the earlier decisions increased terminal MSE by 0.000134 [0.000024, 0.000260]. Averaging all decision clocks gave a smaller change whose interval crossed zero. Earlier forecasts start at clock 6, after each deletion. Each episode has equal weight regardless of length.

## What the verification does

From the repository root with NumPy available, run

```sh
PYTHONPATH=src python -c 'from pathlib import Path; from retention.environments.motion import verify; print(verify(Path("evidence/motion")))'
```

The verifier reads `episodes.npz`, checks its SHA-256 and recomputes every reported number against `reference.json`. Stored values include losses at both horizons for each seed and episode, indices of retained frames, cue indices, family membership, query clocks and sums of pre-query errors. The same full-history reference is averaged over three world-model fits. Earlier sums and counts suffice for the reported windows. The compact export cannot reconstruct individual earlier decisions.

The `paired` arrays give the signed mean difference, 2.5th percentile and 97.5th percentile in that order. The 10,000 draws resample whole scene pairs with seed 20261126, holding all trained seeds and siblings together. Negative MSE differences favor the first named method. Cue rates are fractions.

The replay runs without videos, model checkpoints or access to a cluster. To rebuild the evidence from the archived `matched_targets_20261210` and `motion_v2_per_step_20261210` files, run `python evidence/motion/export.py /path/to/runs`. Retraining requires the original simulation data, frozen world-model weights, encoded histories, forecast tables and training recipes.

## Train a new selector on external data

Use the same adapter for any fixed-length batch of episodes. Export one NumPy file per split with `features[N,T,D]` for the causal selector inputs, `forecasts[N,T,T,H,Dout]` for each surviving pair, `observed[N,H,Dout]` for the measured future and `full[N,H,Dout]` for the frozen world model's full-history forecast. Use Motion horizons +3 and +6. All forecasts must share the same decoder, query, targets and four recent frames per episode. Exclude those four frames from the T historical candidates. To average loss over multiple world models, concatenate their output coordinates and repeat the ground truth in the same order.

```python
import numpy as np
from retention.environments.forecasts import Forecasts
from retention.methods.neural import greedy
from retention.training import fit_networks

def load_split(path):
    with np.load(path, allow_pickle=False) as data:
        return Forecasts(**dict(data))

train = load_split("train.npz")
test = load_split("test.npz")
config = {
    "optimizer": {"width": 48, "batch_size": 64},
    "starts": ["cold", "warm"],
    "initialization": {"mode": "ce", "objective": "mse", "epochs": 2},
    "epochs": 10,
    "arms": {
        "observed": {"mode": "exact", "objective": "mse"},
        "copy": {"mode": "imitation", "objective": "imitation"}
    }
}
for name, run in fit_networks(train, config, seed=17):
    ids = greedy(run.policy, test.features).numpy()
    print(name, test.measure(ids)["mse_by_horizon"].mean(0))
```

These settings illustrate a new terminal-query fit. The historical flags and optimizer schedules remain in the original study. Use a common eligible length within each fit or prepare separate fixed-length cohorts. Padding would create extra deletion choices. Keep both siblings of each scene in the same split. Only the imitation objective needs `full`. The portable replay contains selected pairs and scores, so it cannot supply the counterfactual training forecasts.
