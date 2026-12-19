"""Check and score all common-action development branches in the LIBERO F1 screen."""
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import physical_libero as f


def load(seed, directory=None):
    path = f.OUT/"families"/f"seed_{seed}.json"
    run = json.loads(path.read_text())
    h = run["metadata"]
    if run["family"] != seed or h["source"] != f.sha(Path(f.__file__)) or h["protocol"] != f.sha(f.OUT/"protocol.md"):
        raise ValueError("Wrong study or changed script")
    if directory is not None and run["state_file_sha256"] != f.sha(directory/f"seed_{seed}.npz"):
        raise ValueError("Snapshot hash")
    if [r["mu"] for r in run["siblings"]] != list(f.MU):
        raise ValueError("Friction ordering")
    n = 88
    for r in run["siblings"]:
        if r["recent"] != run["siblings"][0]["recent"]:
            raise ValueError("Different recent planner inputs")
        if len(r["choices"]) != 16 or r["repeated_id"] != 0 or len(r["probes"]) != 3:
            raise ValueError("Incomplete branch set")
        for x in r["probes"]+r["choices"]:
            if x["success"] != bool(x["reward"]) or x["reward"] not in (0., 1.):
                raise ValueError("Native reward mismatch")
            if not np.isfinite(x["effort"]) or x["effort"] < 0:
                raise ValueError("Missing effort")
            np.testing.assert_allclose(np.linalg.norm(x["quat"]), 1., rtol=0, atol=1e-8)
            np.testing.assert_allclose(np.linalg.norm(np.asarray(x["position"][:2])-[-.05, .21]),
                                       x["distance"], rtol=0, atol=1e-7)
            n += x["steps"]
        n += 4+r["choices"][0]["steps"]
    if n != run["environment_steps"]:
        raise ValueError("Simulator call count")
    return run


def features(rows):
    recent = np.asarray([r["recent"] for r in rows], dtype=np.int32)
    history = np.asarray([[p["signals"] for p in r["probes"]] for r in rows], dtype=np.int32)
    n = len(recent)
    if history.shape != (n, 3, 40, 10) or recent.shape != (n, 4, 10):
        raise ValueError("Incorrect channel or query count")
    displacement = history[:, :, -1, :3]-history[:, :, 0, :3]
    if np.abs(displacement).max() >= 2**15:
        raise ValueError("Displacement overflow")
    return dict(recent=recent.reshape(n, -1),
                history=np.column_stack((history.reshape(n, -1), recent.reshape(n, -1))),
                compact=np.column_stack((displacement.reshape(n, -1), recent.reshape(n, -1))))


def predict(train, val, outcomes, k=5):
    if len(train) < k or len(outcomes) != len(train):
        raise ValueError("Insufficient training cases")
    scores, counts = [], []
    for inputs in val:
        dist = np.sum((train.astype(np.int64)-inputs)**2, axis=1)
        mask = dist <= np.partition(dist, k-1)[k-1]
        counts.append(int(mask.sum()))
        scores.append(outcomes[mask].mean(0))
    return np.array(scores).argmax(-1), counts


def outcomes(rows):
    native = np.array([[r["success"] for r in packet["choices"]] for packet in rows])
    y = np.array([[r["position"][1] for r in packet["choices"]] for packet in rows])
    fine = np.abs(y[:, None, :]-np.asarray(f.GOALS)[None, :, None]) <= .009
    return {"original_goal": native[:, None, :], "precision": fine & native[:, None, :]}


def bounds(table):
    if table.ndim != 4 or table.shape[1] != 3 or table.shape[-1] != 16:
        raise ValueError("Expected paired family x 3 x goals x 16 array")
    best = table.max(-1, keepdims=True)
    common = (table == best).all(1).any(-1)
    state = best[..., 0].mean((1, 2))
    recent = table.mean(1).max(-1).mean(1)
    if (state < recent-1e-12).any():
        raise ValueError("Invalid information gain")
    return dict(state_best=state, common_best=recent, no_common_optimum=1.-common.mean(1),
                all_fail=1.-table.any(-1).mean((1, 2)))


def stats(x, draws):
    v = np.asarray(x)*100.
    q = np.percentile(v[draws].mean(1), [2.5, 97.5])
    return dict(points=v.mean(), lo=q[0], hi=q[1], by_family=v.tolist())


def score(fit, evaluation, draws):
    train = [s for family in fit for s in family["siblings"]]
    test = [s for family in evaluation for s in family["siblings"]]
    a, b = features(train), features(test)
    n = len(evaluation)
    results = {}
    for setting, table in outcomes(test).items():
        train_targets = outcomes(train)[setting]
        ng = table.shape[1]
        arms, counts = {}, {}
        for key in a:
            arms[key], counts[key] = predict(a[key], b[key], train_targets)
        prior = train_targets.reshape(len(fit), 3, ng, 16).mean(0)
        arms["known_friction"] = np.tile(prior.argmax(-1), (n, 1))
        arms["nominal_fixed"] = np.tile(prior[1].argmax(-1), (n*3, 1))
        val = table.reshape(n, 3, ng, 16)
        metrics = bounds(val)
        by_friction = {}
        for key, ids in arms.items():
            got = np.take_along_axis(table, ids[..., None], -1)[..., 0].reshape(n, 3, ng)
            metrics[key] = got.mean((1, 2))
            by_friction[key] = [stats(x.mean(-1), draws) for x in got.transpose(1, 0, 2)]
        if not (arms["recent"].reshape(n, 3, ng) == arms["recent"][::3, None, :]).all():
            raise ValueError("Recent controller used unequal actions")
        if not (metrics["recent"] <= metrics["common_best"]+1e-12).all():
            raise ValueError("Recent score exceeds its ceiling")
        contrasts = {}
        for a1, a2 in (("state_best", "common_best"), ("history", "recent"), ("compact", "recent"),
                       ("history", "compact"), ("history", "common_best"), ("known_friction", "recent")):
            contrasts[a1+"_minus_"+a2] = stats(metrics[a1]-metrics[a2], draws)
        results[setting] = dict(metrics={k: stats(x, draws) for k, x in metrics.items()},
                                effects=contrasts, predictions={k: x.tolist() for k, x in arms.items()},
                                by_friction=by_friction, selected_neighbor_count=counts)
    return results


def aggregate():
    root = f.ROOT/"build/libero_physical/f1"
    ids = (*f.FIT, *f.VAL)
    runs = [load(i, root) for i in ids]
    fixture = load(0, root)
    if any(x["metadata"] != runs[0]["metadata"] for x in runs) or len({x["state_file_sha256"] for x in runs}) != len(runs):
        raise ValueError("Shared initial setup or different environments")
    sig = {i: f.sha(f.OUT/"families"/f"seed_{i}.json") for i in (0, *ids)}
    boot = np.random.default_rng(65433).integers(0, len(f.VAL), (20_000, len(f.VAL)))
    fit, evaluation = runs[:len(f.FIT)], runs[len(f.FIT):]
    outcomes_by_setting = score(fit, evaluation, boot)
    decisions = [r for x in evaluation for s in x["siblings"] for r in s["choices"]]
    probes = [r for x in evaluation for s in x["siblings"] for r in s["probes"]]
    recent = np.array([x["siblings"][0]["recent"] for x in evaluation])
    return dict(metadata=runs[0]["metadata"], source=f.sha(Path(__file__)), inputs=sig,
                analysis=f.sha(f.OUT/"analysis.md"), train=f.FIT, validation=f.VAL, draws=len(boot),
                bootstrap=65433, simulator_steps=sum(x["environment_steps"] for x in runs),
                fixture_steps=fixture["environment_steps"], fit_eval_cpu_wall_s_sum=sum(x["elapsed"] for x in runs),
                matched_families=len(evaluation), distinct_recent=len(np.unique(recent.reshape(len(recent), -1), axis=0)),
                decisions=len(decisions), off_table=sum(x["outside"] for x in decisions),
                contact_probes=sum(x["contact_count"] > 0 for x in probes), probes=len(probes),
                scores=outcomes_by_setting)


def main():
    data = aggregate()
    out = f.OUT/"summary.json"
    payload = json.dumps(data, indent=2, allow_nan=False)+"\n"
    if out.exists():
        if payload != out.read_text():
            raise ValueError("Previous results changed")
    else:
        with out.open("x") as fobj:
            fobj.write(payload)
    for name, results in data["scores"].items():
        print(name)
        for row in ("metrics", "effects"):
            for key, score_row in results[row].items():
                print(key, *(round(score_row[k], 2) for k in ("points", "lo", "hi")))


if __name__ == "__main__":
    main()
