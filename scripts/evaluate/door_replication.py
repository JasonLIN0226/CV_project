"""Fresh source-only Panda pulls with the five original development choices frozen."""
import hashlib
import json
import os
from math import comb
from pathlib import Path

import numpy as np

import door_online_memory as trial
from bounded_memory.environments import door_gripper
from bounded_memory.methods import door_online


OUT = Path("runs/door_replication_20261212")


def signature(spec):
    return json.dumps(spec, sort_keys=True, allow_nan=False)


def report(rows, plan):
    def outcomes(name):
        return [r["pulls"][r["actions"][name]] for r in rows]

    arms = {}
    for name in plan["policies"]:
        pulls = outcomes(name)
        arms[name] = dict(
            successes=sum(o["success"] for o in pulls),
            success=np.mean([o["success"] for o in pulls]),
            angle_mae_rad=np.mean([abs(o["goal_error_rad"]) for o in pulls]),
            bilateral=np.mean([o["bilateral"] for o in pulls]),
            impulse_ns=np.mean([o["impulse_ns"] for o in pulls]),
            work_j=np.mean([o["positive_arm_work_j"] for o in pulls]),
            same_action_as_fixed=sum(r["actions"][name] == plan["best_fixed"] for r in rows))
    full, fixed = outcomes("full"), outcomes("fixed_feedback")
    delta = np.array([int(a["success"]) - int(b["success"]) for a, b in zip(full, fixed)])
    wins = int((delta == 1).sum())
    losses = int((delta == -1).sum())
    discordant = wins + losses
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant
    rng = np.random.default_rng(plan["seeds"]["bootstrap"])
    boot = rng.choice(delta, size=(20000, len(rows))).mean(axis=1)
    primary = dict(full_only=wins, fixed_only=losses, full_minus_fixed=delta.mean(),
                   paired_ci95=np.quantile(boot, [.025, .975]).tolist(), exact_mcnemar_p=min(1., 2*tail))
    return dict(n=len(rows), primary=primary, arms=arms, executed_pulls=sum(len(r["pulls"]) for r in rows))


def main():
    job = os.environ["SLURM_JOB_ID"]
    plan_file = OUT/"plan.json"
    plan = json.loads(plan_file.read_text())
    source = Path(plan["source"])
    model_file = source/"initial_models.json"
    init = json.loads(model_file.read_text())
    assert init["best_fixed"] == plan["best_fixed"] == 6
    assert list(trial.CONTROLLERS[6]) == plan["controller"]
    assert init["weights"] == plan["weights"] and trial.TOLERANCE == .02
    assert init["train"] == 64 and init["validation"] == 16
    old = [source/f"development_{i:02}.json" for i in range(4)]
    seen = set()
    for path in old:
        data = json.loads(path.read_text())
        assert data["controllers"] == [list(c) for c in trial.CONTROLLERS]
        seen.update(signature(r["spec"]) for r in data["rows"])
    assert len(seen) == 80
    paths = [plan_file, model_file, *old, Path(__file__), Path(trial.__file__),
             Path(door_gripper.__file__), Path(door_online.__file__)]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    seeds = plan["seeds"]
    rng = np.random.default_rng(seeds["specs"])
    router = np.random.default_rng(seeds["router"])
    learners = {n: door_online.Learner(n, init) for n in plan["policies"]}
    robot = door_gripper.DoorGripper(seed=seeds["robot"])
    rows = []
    try:
        for i in range(plan["n"]):
            spec = trial.trial_spec(rng, shifted=False)
            key = signature(spec)
            assert key not in seen
            seen.add(key)
            history, image = trial.prefix(robot, spec)
            state = robot.snapshot()
            uniforms = router.random(len(history["records"]))
            decisions = {n: p.plan(history, uniforms) for n, p in learners.items()}
            actions = {n: int(d["action"]) for n, d in decisions.items()}
            assert actions["fixed_feedback"] == plan["best_fixed"]
            assert all(d["adapter_norm"] == 0 and d["weights"].tolist() == plan["weights"]
                       for d in decisions.values())
            pulls = {}
            for a in sorted(set(actions.values())):
                robot.restore(state)
                pulls[a] = trial.pull(robot, a, history["goal_cm"], spec["goal_angle"], image)
            rows.append(dict(index=i, spec=spec, actions=actions, pulls=pulls,
                             prefix_hash=hashlib.sha256(state.tobytes()).hexdigest(),
                             prefix_bilateral=history["bilateral_prefix"]))
            if (i+1) % 8 == 0:
                print(f"Source trials completed {i+1}/{plan['n']}")
    finally:
        robot.close()
    assert len(rows) == len({r["prefix_hash"] for r in rows}) == 64
    summary = report(rows, plan)
    with (OUT/f"source_{job}.json").open("x") as f:
        json.dump(dict(job=job, hashes=hashes, summary=summary, rows=rows), f,
                  allow_nan=False, default=lambda v: v.item())
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
