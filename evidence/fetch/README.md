# FetchSlide timed handoff

The arm probes eight near and eight far parts. A policy keeps two one-byte measurements and chooses one of 64 loads. The same arm stroke must move both parts to within 30 mm of 280 mm and 170 mm respectively at 1.04 s, with contact and no violation. This modified MuJoCo task has a single commitment. The bundle supports fresh selector training and scoring against recorded physical outcomes. The optional headless simulator can regenerate the physical measurements and outcomes. The world model remains frozen throughout.

## Reproduce

From the repository root, with NumPy installed, run the six environment tests.

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_fetch.py
```

These tests refit all twelve combinations of objective and continuation from the training split. They check every retained byte and each of the 98,304 resulting commands against the critic archive. The independent replay also checks the four cost tables, 835,584 archived commands across both studies, eleven controls and 198 paired intervals. A compact example for a single fitted policy follows.

```python
from pathlib import Path
from retention.environments import fetch
from retention.methods import value

root = Path("evidence/fetch")
train = fetch.load(root, "train")
policy = value.fit(train.symbols, train.costs("regret"), continuation="greedy")
test = fetch.load(root, "critic")
ids = policy.select(test.symbols)
print(test.measure(ids)["success"].mean())  # 6040 / 8192
print(fetch.verify(root)["critic"]["primary"])
```

## Recorded data

| Split | Physical seeds | Inventories per setup | Permutation seed |
|---|---|---:|---:|
| train | 72500–72547 | 48 | 731140 |
| dev | 73100–73163 | 128 | 89571 |
| neural | 82100–82163 | 128 | 190913 |
| critic | 82800–82863 | 128 | 190915 |

Each setup has 16 parts per role. Its 256 joint outcomes were physically simulated from matched resets. The inventories draw eight parts per role without replacement. Rows are grouped by setup. The 95% intervals use 20,000 paired draws of 64 setups after averaging inventories and, for neural policies, seeds 17, 29 and 43 within setup. Neural and critic are separate evaluation sets. The original development winner was full-history imitation. The primary critic comparisons against it and the fixed-survivor control were locked before either evaluation was scored.

* The original archive `build/fetch_pairing/rack/pickup.npz` supplied `train.npz` (xt, yt[..., 0]), `dev.npz` (x, y[..., 0]) and `model.npz` (world = t[..., 0], centers = c, prior = p). The first four bits of x store an address. The low four store the response class obtained by clustering training-calibrated log travel and impulse. In y the load index is 8 times the near address plus the far address minus 8. Class 16 in either axis of the 17 × 17 world model denotes a missing measurement. The decoder picks the first largest success probability.
* `neural.npz` and `critic.npz` are byte-identical copies of `actions.npz` from `runs/fetch_learned_20261219` and `runs/fetch_critic_20261219`. The prefixed lock and result JSON files are unchanged. Keys ending in `_memory` and `_action` are reference decisions. Scoring uses only x and y. The source locks mention original files for provenance. There is no runtime dependency on that checkout.
* The [manifest](manifest.json) pins all files, both source inputs and SHA-256 hashes of the original float32 training costs in C order. The other controls include recurrent policies and privileged bounds. Only their per-setup scores are available here. The two-byte planners, threshold, FIFO and random baselines plus recent-only and full-history controls are recomputed.

## Optional physical replay

Install the reference versions in a Python 3.11 environment. Run from the repository root.

```sh
python -m pip install numpy==1.26.4 gymnasium==1.4.0 gymnasium-robotics==1.4.2 mujoco==3.3.7
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m retention.environments.fetch_sim --split critic --indices 0
FETCH_SIM_TESTS=1 python -m unittest discover -s tests -p test_fetch_sim.py
```

Indices start at zero within each split. For each setup the simulator executes 32 calibration probes and all 256 joint loads from restored states, reusing branches across inventory draws. It verifies that all loads are covered and that the reconstructed response codes and every binary outcome match the bundle. On the two evaluation splits it also checks the archived retained bytes against the new measurements and decodes the commands again. The optional test covers training setup 72500 and held-out setup 82800. These are deterministic checks of existing trials. Exact reproduction can depend on simulator and CPU versions.

The replay duplicates the puck in the installed FetchSlide-v4 XML in memory and sets mass, friction, reset positions and servo actions from the original physical protocol. The fixed encoder shift and scale come from `runs/fetch_pairing_20261214/pickup_panel.json` in the working snapshot. No external checkout is needed for this replay. To rebuild the entire evidence bundle from the working snapshot, see [the optional exporter](export.py).
