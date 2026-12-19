"""Rebuild this release using the working snapshot and recorded physical data.

From the portable root run
    PYTHONPATH=src python evidence/fetch/export.py SNAPSHOT NEW_DIRECTORY

SNAPSHOT is the full working checkout. Use its build/fetch_pairing/rack/pickup.npz
if present. Otherwise supply build/fetch_pairing/{manufacture,recheck}.npz, the
48 training and 64 development fixtures described in runs/fetch_pairing_20261214.
For a physical rebuild, in a disposable snapshot with the two matching JSON
receipts moved aside, run the original collector from the snapshot root
    python -m scripts.evaluate.fetch_pairing_grades 2 manufacture recheck
Keep the original receipts in the source checkout for integrity verification.
The collector uses MuJoCo 3.3.7 and Gymnasium Robotics 1.4.2. The evaluation
commands and outcomes come from the two sealed actions.npz files, so no
held-out simulator run, extra training or downloaded checkpoints are required.
Reference export environment: Python 3.11, NumPy 1.26.4.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from retention.environments import fetch


PANEL = "runs/fetch_pairing_20261214"
PICKUP = "build/fetch_pairing/rack/pickup.npz"
COSTS = "build/fetch_learned_20261219/costs.npz"


def read(path):
    return json.loads(path.read_text())


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen input changed: {path}")


def inventories(source, name, panel, repetitions, seed):
    receipt = read(source / PANEL / f"{name}.json")
    path = source / "build/fetch_pairing" / f"{name}.npz"
    check(path, receipt["sha256"])
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seed"], receipt["seeds"])
        signals = np.stack([data["probe_delta"][..., 0], data["probe_impulse"][..., 0]], -1)
        z = (np.log(np.maximum(.001, signals)) - panel["shift"]) / panel["scale"]
        codes = ((z[..., None, :] - panel["center"])**2).sum(-1).argmin(-1)
        travel = data["trace"][..., -1, [3, 6]] - data["history"][:, None, None, -1, [3, 6]]
        valid = data["contact"][..., 0] & ~data["violation"]
        hits = valid & (np.abs(travel - [.28, .17]) <= .03).all(-1)
    order = np.random.default_rng(seed).random((len(codes), repetitions, 2, 16)).argsort(-1)[..., :8]
    codes = np.take_along_axis(codes[:, None], order, axis=3).reshape(-1, 16)
    y = hits[np.arange(len(hits))[:, None, None, None], order[:, :, 0, :, None], order[:, :, 1, None, :]]
    return (codes + 16 * np.arange(16)).astype(np.uint8), y.reshape(-1, 64).astype(np.uint8)


def export(source, dest):
    frozen = source / "runs/fetch_learned_20261219/lock.json"
    files = read(frozen)["files"]
    panel_path = f"{PANEL}/pickup_panel.json"
    check(source / panel_path, files[panel_path])
    panel = read(source / panel_path)
    world = np.asarray(panel["model"])[..., 0]
    centers, prior = np.asarray(panel["center"]), np.asarray(panel["probabilities"])
    if (source / PICKUP).is_file():
        check(source / PICKUP, files[PICKUP])
        with np.load(source / PICKUP, allow_pickle=False) as d:
            x, y, dev_x, dev_y = d["xt"], d["yt"][..., 0], d["x"], d["y"][..., 0]
    else:
        x, y = inventories(source, "manufacture", panel, 48, 731140)
        dev_x, dev_y = inventories(source, "recheck", panel, 128, 89571)

    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / "model.npz", world=world, centers=centers, prior=prior)
    np.savez_compressed(dest / "train.npz", x=x, y=y)
    np.savez_compressed(dest / "dev.npz", x=dev_x, y=dev_y)
    for split, run in [("neural", "learned"), ("critic", "critic")]:
        folder = source / f"runs/fetch_{run}_20261219"
        record = read(folder / "results.json")
        for key in ("lock", "actions"):
            check(folder / ("actions.npz" if key == "actions" else "lock.json"), record[key])
        copyfile(folder / "actions.npz", dest / f"{split}.npz")
        for key in ("lock", "results"):
            copyfile(folder / f"{key}.json", dest / f"{split}_{key}.json")

    train = fetch.Fetch(x, y, world, centers, prior, np.arange(72500, 72548).repeat(48))
    manifest = {
        "source": {key: files[key] for key in (PICKUP, COSTS)},
        "cost_arrays": {k: sha256(train.costs(k).tobytes()).hexdigest()
                        for k in ("mse", "rank", "regret", "imitation")},
        "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())},
    }
    expected = Path(__file__).with_name("manifest.json")
    if expected.is_file() and manifest != read(expected):
        raise ValueError("Rebuilt bundle differs from the released manifest")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
