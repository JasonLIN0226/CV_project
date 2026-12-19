"""Paired action success from sparse calibration RGB in the F1 development screen."""
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as q


def distance(images, n_fit):
    if images.dtype not in (np.int16, np.uint8):
        raise ValueError("Expected raw pixels or signed pixel changes")
    x = images.reshape(len(images), -1)
    distances = np.zeros((len(x)-n_fit, n_fit))
    for k in range(0, x.shape[1], 8192):
        values = x[:, k:k+8192].astype(np.float64)
        train, val = values[:n_fit], values[n_fit:]
        distances += ((val**2).sum(1, keepdims=True)+(train**2).sum(1)-2*val @ train.T)
    if not np.array_equal(distances, np.rint(distances)) or (distances < 0).any():
        raise ValueError("Pixel distance")
    for v in (0, len(distances)-1):
        a = x[v+n_fit].astype(np.int64)
        for t in (0, n_fit-1):
            assert distances[v, t] == ((a-x[t])**2).sum()
    return distances


def predict(d, targets):
    valid = d <= np.partition(d, 4, axis=1)[:, 4:5]
    if not (valid.sum(1) >= 5).all():
        raise ValueError("Neighbour count")
    return (valid @ targets.reshape(len(targets), -1).astype(np.int64)).reshape(len(d), targets.shape[1], 16).argmax(-1)


def read(seed):
    path = f.ROOT/f"build/libero_physical/rgb_saved/seed_{seed}.npz"
    rec = json.loads((f.OUT/f"rgb_saved/seed_{seed}.json").read_text())
    if rec["seed"] != seed or rec["array_sha256"] != f.sha(path):
        raise ValueError("RGB order or input")
    if (rec["validation_sha256"] != f.sha(f.OUT/f"families/seed_{seed}.json")
            or rec["protocol"] != f.sha(f.OUT/"vision_protocol.md")
            or rec["script"] != f.sha(Path(__file__).with_name("physical_libero_vision.py"))
            or (rec["matched_snapshots"], rec["matched_calibrations"]) != (3, 9)):
        raise ValueError("Replay or protocol")
    x = np.load(path, allow_pickle=False)["rgb"]
    if f.sha(x.tobytes()) != rec["rgb_sha256"] or x.shape != (3, 11, 128, 128, 3):
        raise ValueError("Changed pixels")
    if np.count_nonzero(x[:, -4:] != x[:1, -4:]) != rec["diff_channels"]:
        raise ValueError("Recent comparison")
    return x, rec


def main():
    ids = (*f.FIT, *f.VAL)
    rows = [s for i in ids for s in q.load(i)["siblings"]]
    n, n_fit = len(f.VAL), 3*len(f.FIT)
    rgb, receipts = zip(*(read(i) for i in ids))
    all_rgb = np.concatenate(rgb)
    now = distance(all_rgb[:, -4:], n_fit)
    tables = dict(recent=now, history=now+distance(all_rgb[:, :7], n_fit),
                  changes=now+distance(all_rgb[:, 1:7].astype(np.int16)-all_rgb[:, :1], n_fit))
    draws = np.random.default_rng(65433).integers(0, n, (20_000, n))
    scores = {}
    for setting, outcomes in q.outcomes(rows).items():
        actual = {}
        ids_by_arm = {}
        for name, d in tables.items():
            chosen = predict(d, outcomes[:n_fit])
            ids_by_arm[name] = chosen.tolist()
            picked = np.take_along_axis(outcomes[n_fit:], chosen[..., None], axis=-1)
            actual[name] = picked.reshape(n, -1).mean(1)
        scores[setting] = dict(metrics={k:q.stats(x, draws) for k, x in actual.items()},
                               effects={k+"_minus_recent":q.stats(actual[k]-actual["recent"], draws)
                                        for k in ("history", "changes")}, actions=ids_by_arm)
    result = dict(scores=scores, train=f.FIT, validation=f.VAL, bootstrap=65433, draws=len(draws),
                  scorer=f.sha(Path(__file__)), protocol=f.sha(f.OUT/"vision_protocol.md"),
                  matched_fit=sum(x["diff_channels"] == 0 for x in receipts[:len(f.FIT)]),
                  matched_eval=sum(x["diff_channels"] == 0 for x in receipts[len(f.FIT):]),
                  receipts={k:f.sha(f.OUT/f"rgb_saved/seed_{k}.json") for k in ids})
    out = f.OUT/"vision_summary.json"
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if out.exists():
        if text != out.read_text():
            raise ValueError("Changed result")
    else:
        with out.open("x") as handle:
            handle.write(text)
    print("matched", result["matched_fit"], result["matched_eval"])
    for name, row in scores.items():
        for k, v in (row["metrics"] | row["effects"]).items():
            print(name, k, *(round(v[b], 2) for b in ("points", "lo", "hi")))


if __name__ == "__main__":
    main()
