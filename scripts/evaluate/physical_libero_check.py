"""Independent arithmetic audit with explicit per-image distances and grouped resampling."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.evaluate import physical_libero as f


def interval(values, draws):
    family = np.asarray(values, dtype=float).reshape(16, -1).mean(1)*100
    boot = (draws*family).sum(1)/16
    return np.array([family.mean(), *np.quantile(boot, [.025, .975])])


def verify():
    out = f.OUT
    paths = ("summary.json", "vision_summary.json", "e3.json")
    raw, vision, e3 = (json.loads((out/name).read_text()) for name in paths)
    work = f.ROOT/"build/libero_physical"
    rows, images = [], []
    for seed in (*f.FIT, *f.VAL):
        sample = json.loads((out/f"families/seed_{seed}.json").read_text())
        assert sample["family"] == seed
        rows.append(sample["siblings"])
        with np.load(work/f"rgb_saved/seed_{seed}.npz", allow_pickle=False) as data:
            frames = data["rgb"]
            assert np.all(frames[0:1, -4:] == frames[:, -4:])
            images.append(frames)
    traj = np.concatenate(images)
    dist = np.empty((48, 36, 11), dtype=np.int64)
    for i, x in enumerate(traj[36:]):
        for j, y in enumerate(traj[:36]):
            diff = x.astype(np.int32)-y
            dist[i,j] = np.sum(diff*diff, axis=(1,2,3))
    native, precision = [], []
    for family in rows:
        for sibling in family:
            native.append([x["reward"] for x in sibling["choices"]])
            precision.append([[int(x["reward"] and abs(x["position"][1]-g) <= .009)
                               for x in sibling["choices"]] for g in f.GOALS])
    before, after = np.asarray(precision)[:36], np.asarray(precision)[36:]
    draws = np.random.default_rng(65433).choice(16, (20_000, 16))
    counts = np.stack([(draws == i).sum(1) for i in range(16)], 1)
    labels_checked = 0
    def check(row, values):
        nonlocal labels_checked
        expected = [row[k] for k in ("points", "lo", "hi")]
        np.testing.assert_allclose(interval(values, counts), expected, atol=1e-9, rtol=0)
        labels_checked += 1

    for label, y in (("original_goal", np.array(native)[36:,None,:]), ("precision", after)):
        table = y.reshape(16, 3, -1, 16)
        state = table.max(-1).mean((1,2))
        common = table.mean(1).max(-1).mean(-1)
        check(raw["scores"][label]["effects"]["state_best_minus_common_best"], state-common)
        for result in (raw, vision):
            record = result["scores"][label]
            acts = record["predictions"] if "predictions" in record else record["actions"]
            for k, ids in acts.items():
                check(record["metrics"][k], y[np.arange(48)[:,None], np.arange(y.shape[1]), ids])

    def nearest(indices):
        d = dist[:, :, list(indices)].sum(-1)
        outcomes = []
        for p in d:
            keep = p <= sorted(p)[4]
            outcomes.append(before[keep].sum(0).argmax(-1))
        return np.array(outcomes)

    def achieved(commands):
        return after[np.arange(48)[:,None], np.arange(3), commands].astype(float)

    baseline = (7, 8, 9, 10)
    choices = {pair: nearest((*pair, *baseline)) for pair in combinations(range(7), 2)}
    values = np.stack([achieved(action) for action in choices.values()])
    actions = {k:np.array(v) for k, v in e3["actions"].items()}
    assert np.array_equal(actions["history"], nearest(tuple(range(11))))
    assert np.array_equal(actions["recent"], nearest(baseline))
    for k, pair in dict(fifo=(5,6), fixed=(2,4), coverage=(0,6), contact=(1,5)).items():
        assert np.array_equal(actions[k], choices[pair])
    for label, all_paths in e3["paths"].items():
        for row, path in enumerate(all_paths):
            assert path[0] == [0, 1] and len(path) == 6
            for t, (a, b) in enumerate(zip(path[:-1], path[1:]), 2):
                assert set(b) <= {*a,t} and b[0] < b[1]
            ids = choices[tuple(path[-1])][row]
            if label == "causal":
                assert np.array_equal(actions["causal"][row], ids)
            else:
                g = int(label)
                assert actions["advance_goal"][row,g] == ids[g]
    actual = {k:achieved(a) for k,a in actions.items()}
    actual["random"] = values.mean(0)
    actual["goal_pair_ceiling"] = values.max(0)
    actual["shared_pair_ceiling"] = values[values.sum(-1).argmax(0), np.arange(48)]
    actual["gru"] = np.stack([actual[f"gru_{s}"] for s in (17, 29, 43)]).mean(0)
    for k, y in actual.items():
        check(e3["scores"][k], y)
    for k, row in e3["effects"].items():
        a, b = k.split("_minus_")
        check(row, actual[a]-actual[b])
    replayed, steps = 0, 0
    for i, seed in enumerate(f.VAL):
        item = json.loads((out/f"replayed/seed_{seed}.json").read_text())
        assert item["e3_sha"] == f.sha(out/"e3.json") and item["seed"] == seed
        available = {(r["sibling"], r["action"]) for r in item["commands"]}
        expected = {(j, int(k)) for j in range(3) for name in ("fixed","causal","reactive")
                    for k in actions[name][3*i+j]}
        assert available == expected
        replayed += len(available)
        steps += sum(r["steps"] for r in item["commands"])
    return dict(replayed_commands=replayed, replayed_steps=steps, estimates_checked=labels_checked,
                phase_branches=28*3*16, verified_pair_outputs=int(values.size),
                source=f.sha(Path(__file__)), reports={k:f.sha(out/k) for k in paths})


if __name__ == "__main__":
    result = verify()
    path = f.OUT/"verification.json"
    if path.exists():
        assert result == json.loads(path.read_text())
    else:
        with path.open("x") as h:
            h.write(json.dumps(result, indent=2)+"\n")
    print(result)
