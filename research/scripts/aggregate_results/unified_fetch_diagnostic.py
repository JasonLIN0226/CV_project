"""Post-selection FetchSlide diagnostics using only recorded pairs and physical outcomes."""
from pathlib import Path
import json
import os
import numpy as np
from scripts.aggregate_results import unified_retention as base
from scripts.aggregate_results.unified_tuned import ROOT, ORIGINAL


def analyze(x, y, model, kept, commands):
    rows = np.arange(len(x))
    observed = np.take_along_axis(x, kept, 1)
    ids = observed >> 4
    np.testing.assert_array_equal(ids, kept)
    assert np.all(ids[:, 0] < ids[:, 1])
    roles = (ids[:, 0] < 8) & (ids[:, 1] >= 8)
    grid = np.full_like(x, 16, dtype=int)
    grid[rows[:, None], ids] = observed % 16
    predicted = model[grid[:, :8, None], grid[:, None, 8:]].reshape(len(x), 64)
    np.testing.assert_array_equal(predicted.argmax(1), commands)
    ties = (predicted == predicted.max(1, keepdims=True)).sum(1) > 1
    pair = np.where(roles, ids[:, 0]*8+ids[:, 1]-8, 0)
    feasible = roles & (y[rows, pair] == 1)
    loaded = roles & (pair == commands)
    success = y[rows, commands] == 1
    failure = np.stack((~roles, roles & ~feasible, feasible)) & ~success
    np.testing.assert_array_equal(failure.sum(0), 1-success.astype(float))
    return np.stack([roles, feasible, loaded, ties, success, *failure]).reshape(-1, 64, 128).mean(2)


def main():
    root = Path(os.environ["PUSHT_ARCHIVE_REPO"])
    held = Path(os.environ["UNIFIED_FETCH_TEST"])
    train = root/"build/fetch_pairing/rack/pickup.npz"
    assert base.digest(held) == "13d8f2663d25f15384752a5227ee8c3d3d8e3cd1529c10f8d42d70062499ba41"
    assert base.digest(train) == "b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed"
    data = base.arrays(held)
    x, y = data["x"], data["y"]
    with np.load(train, allow_pickle=False) as values:
        model = values["t"][..., 0]
    assert x.shape == (8192, 16) and y.shape == (8192, 64)
    fields = ["One of each role", "Retained pair would succeed", "Planner loaded the retained pair",
              "Tied maximum", "Actual success", "Failure, one role missing",
              "Failure, retained pair would fail", "Failure, retained pair would succeed"]
    scores = {}
    for name, folder in (("Default", ORIGINAL), ("Tuned", ROOT)):
        runs = []
        for seed in base.SEEDS:
            meta, r = base.fit(folder, "fetch/pickup", seed)
            if name == "Tuned":
                assert meta["selection"] == base.digest(ROOT/"selection.json")
            runs.append(analyze(x, y, model, r["kept"], r["command"]))
        scores[name] = np.mean(runs, axis=0)
    for name, label in (("Fitted values", "future_regret"), ("Imitation", "cold_imitation")):
        tags = [label] if label+"_action" in data else [f"{label}_{s}" for s in base.SEEDS]
        runs = [analyze(x, y, model, (data[t+"_memory"] >> 4).astype(int), data[t+"_action"].astype(int)) for t in tags]
        scores[name] = np.mean(runs, axis=0)
        np.testing.assert_allclose(scores[name][4], data["fixture_"+label])
    draws = np.random.default_rng(base.BOOT).integers(64, size=(base.DRAWS, 64))
    lines = ["# Which puck pairs survive?", "",
             "This descriptive analysis uses the locked policies on the same 64 fixtures. "
             "Each percentage is over all inventories, including those missing a role. "
             "A retained pair is viable if the robot would have succeeded by loading those two pucks. "
             "The frozen planner can choose any of the 64 loads. We verified its chosen load on every record.",
             "", "| Measure | Default | Tuned | Fitted values | Imitation | Tuned minus default [95% CI] |",
             "|---|---:|---:|---:|---:|---:|"]
    for idx, label in enumerate(fields):
        d = 100*(scores["Tuned"][idx] - scores["Default"][idx])
        lo, hi = np.percentile(d[draws].mean(1), (2.5, 97.5))
        cells = " | ".join(f"{v[idx].mean()*100:.2f}" for v in scores.values())
        lines.append(f"| {label} | {cells} | {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", "The last three rows partition all failures. They describe observed behavior. "
                  "Changing a retained record can also change the command, so these groups cannot identify causal effects. "
                  "Imitation starts from random weights. Intervals resample paired fixtures with the training seeds fixed."])
    (ROOT/"fetch_diagnostic.md").write_text("\n".join(lines)+"\n")
    (ROOT/"fetch_fixtures.json").write_text(json.dumps(dict(fields=fields, values={k:v.tolist() for k,v in scores.items()}))+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
