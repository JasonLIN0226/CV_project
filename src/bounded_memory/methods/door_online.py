"""Four-slot stochastic router and an action-conditioned sensor reader for the contact pilot."""

import json

import numpy as np


BUDGET = 4
RECENT = 2
PRIORS = np.array([[0., 0., 0., 0.], [1., 1., .3, .25], [2.5, .5, .2, .25],
                   [.5, 2., .5, .25], [.5, .5, 2., .25]])
ARMS = ("frozen", "selector", "reader", "joint")
CONTROLS = ("recent", "compact", "full", "fixed_feedback", "source_replay")
MODES = ("router", "recent", "compact", "full")


def route(records, weights, uniforms):
    """Consume old records in time order. Only four residents and the score derivative survive."""
    kept = []
    score = np.zeros_like(weights)
    for i, z in enumerate(records):
        kept.append((i, z))
        if len(kept) <= BUDGET:
            continue
        features = np.array([[abs(x[0]), min(abs(x[1]), 2.), min(x[3], 2.), -(i - t) / 12.]
                             for t, x in kept])
        logits = -(features @ weights)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        drop = min(np.searchsorted(np.cumsum(probs), uniforms[i], side="right"), len(kept) - 1)
        score += probs @ features - features[drop]
        kept.pop(drop)
    return np.array([v for _, v in kept]), [i for i, _ in kept], score


def context(history, mode, weights=None, uniforms=None):
    records = np.asarray(history["records"])
    goal = history["goal_cm"]
    old, recent = records[:-RECENT], records[-RECENT:]
    base = np.r_[goal, recent.ravel()]
    if mode == "recent":
        return base, [], None
    if mode == "compact":
        scalar = history["scalar"]
        return np.r_[base, scalar, scalar * goal], [], None
    if mode == "full":
        memory, ids, score = old, [], None
    elif mode == "router":
        memory, ids, score = route(old, weights, uniforms)
    else:
        raise ValueError(mode)
    drive = memory[:, 0]
    weighted = (drive @ memory) / max(drive.sum(), 0.1)
    peak = memory[np.argmax(np.abs(memory[:, 1]))]
    return np.r_[base, memory.mean(0), weighted, peak, weighted[1] * goal], ids, score


def ridge(x, y, penalty):
    regularizer = np.eye(x.shape[1]) * penalty
    regularizer[0, 0] = 1e-8
    return np.linalg.solve(x.T @ x + regularizer, x.T @ y)


def fit_base(x, y):
    x, y = np.asarray(x), np.asarray(y)
    mean = x.mean(0)
    scale = np.maximum(x.std(0), .025)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    # An independent output head for each legal action.
    heads = [ridge(design, target, 4.) for target in y.swapaxes(0, 1)]
    return dict(mean=mean.tolist(), scale=scale.tolist(), heads=np.array(heads).tolist())


class WorldModel:
    def __init__(self, data, target_mean, target_scale):
        self.mean = np.asarray(data["mean"])
        self.scale = np.asarray(data["scale"])
        self.heads = np.asarray(data["heads"])
        self.target_mean = np.asarray(target_mean)
        self.target_scale = np.asarray(target_scale)
        self.adapter = np.zeros((3, len(self.target_mean)))
        self.replay = []

    def predict(self, x):
        x = np.r_[1., (x - self.mean) / self.scale]
        base = np.einsum("f,afk->ak", x, self.heads)
        normalized = (base - self.target_mean) / self.target_scale
        design = np.column_stack((np.ones(len(base)), normalized[:, 1], normalized[:, 3]))
        return base + (design @ self.adapter) * self.target_scale, base, design

    def update(self, base, design, y):
        self.replay.append((design.copy(), (y - base) / self.target_scale))
        self.replay = self.replay[-16:]
        x, residual = (np.stack(v) for v in zip(*self.replay))
        weights = .90 ** np.arange(len(x) - 1, -1, -1)
        self.adapter = np.linalg.solve((x.T * weights) @ x + 4. * np.eye(x.shape[1]),
                                       (x.T * weights) @ residual)


def choose(predictions, goal_cm):
    # The second output is the forecast of terminal fingertip displacement in cm.
    return int(np.abs(predictions[:, 1] - goal_cm).argmin())


def fit(out, n_actions):
    files = sorted(out.glob("development_*.json"))
    if len(files) != 4:
        raise ValueError("all four physical calibration shards are required")
    train, valid = [], []
    for f in files:
        data = json.loads(f.read_text())
        assert len(data["controllers"]) == n_actions and len(data["rows"]) == 20
        for r in data["rows"]:
            (valid if r["validation"] else train).append(r)
    y_train = np.array([[o["y"] for o in r["outcomes"]] for r in train])
    target_mean = y_train.mean((0, 1))
    target_scale = np.maximum(y_train.std((0, 1)), .10)
    models = {}
    rng = np.random.default_rng(9702)
    for mode in MODES:
        xs, ys = [], []
        for r, y in zip(train, y_train):
            candidates = PRIORS if mode == "router" else [None]
            for prior in candidates:
                u = rng.random(len(r["history"]["records"]))
                x, _, _ = context(r["history"], mode, prior, u)
                xs.append(x)
                ys.append(y)
        models[mode] = fit_base(xs, ys)
    reader = WorldModel(models["router"], target_mean, target_scale)
    risks = []
    for prior in PRIORS:
        trial_losses = []
        for i, r in enumerate(valid):
            h = r["history"]
            for repeat in range(4):
                u = np.random.default_rng(300 + 4*i + repeat).random(len(h["records"]))
                x, _, _ = context(h, "router", prior, u)
                pred, _, _ = reader.predict(x)
                action = choose(pred, h["goal_cm"])
                y = np.array(r["outcomes"][action]["y"])
                trial_losses.append(min(4., np.square((y - pred[action]) / target_scale).mean()))
        risks.append(float(np.mean(trial_losses)))
    fixed_errors = np.array([[abs(o["y"][1] - r["history"]["goal_cm"]) for o in r["outcomes"]] for r in valid])
    i = int(np.argmin(risks))
    result = dict(models=models, target_mean=target_mean.tolist(), target_scale=target_scale.tolist(),
                  weights=PRIORS[i].tolist(), baseline=risks[i], development_risks=risks,
                  best_fixed=int(fixed_errors.mean(0).argmin()), train=len(train), validation=len(valid))
    diagnostics = {}
    for name in ("recent", "compact", "full", "frozen", "fixed_feedback"):
        control = Learner(name, result)
        outcomes = []
        for j, row in enumerate(valid):
            h = row["history"]
            decision = control.plan(h, np.random.default_rng(40000 + j).random(len(h["records"])))
            outcomes.append(row["outcomes"][decision["action"]])
        diagnostics[name] = dict(success=float(np.mean([o["success"] for o in outcomes])),
                                 angle_mae_rad=float(np.mean([abs(o["goal_error_rad"]) for o in outcomes])))
    all_outcomes = [o for r in valid for o in r["outcomes"]]
    result["validation_controls"] = diagnostics
    result["validation_physics"] = dict(bilateral=float(np.mean([o["bilateral"] for o in all_outcomes])),
                                        other_contact=float(np.mean([o["other_contact"] for o in all_outcomes])),
                                        feasible=float(np.mean([any(o["success"] for o in r["outcomes"]) for r in valid])))
    (out / "initial_models.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print("fitted from", len(train), "placements; validated on", len(valid), "placements; base router", result["weights"])


class Learner:
    def __init__(self, arm, init):
        self.arm = arm
        self.mode = "router" if arm in (*ARMS, "source_replay") else ("recent" if arm == "fixed_feedback" else arm)
        self.model = WorldModel(init["models"][self.mode], init["target_mean"], init["target_scale"])
        self.weights = np.array(init["weights"], float)
        self.baseline = init["baseline"]
        self.fixed_action = init["best_fixed"]

    def plan(self, history, uniforms):
        x, kept, score = context(history, self.mode, self.weights, uniforms)
        forecasts, base, design = self.model.predict(x)
        a = self.fixed_action if self.arm == "fixed_feedback" else choose(forecasts, history["goal_cm"])
        return dict(action=a, forecast=forecasts[a].copy(), base=base[a].copy(), design=design[a].copy(),
                    score=score, kept=kept, x=x, weights=self.weights.copy(), adapter_norm=float(np.linalg.norm(self.model.adapter)))

    def measure(self, decision, y):
        err = np.asarray(y) - decision["forecast"]
        return float(np.square(err / self.model.target_scale).mean())

    def observe(self, decision, y):
        # Only the chosen physical action's sensors enter an update.
        loss = self.measure(decision, y)
        if self.arm in ("selector", "joint", "source_replay"):
            cost = min(loss, 4.)
            gradient = (cost - self.baseline) * decision["score"]
            self.weights = np.clip(self.weights - .10 * gradient, -4., 4.)
            self.baseline = .9 * self.baseline + .1 * cost
        if self.arm in ("reader", "joint", "source_replay"):
            self.model.update(decision["base"], decision["design"], np.asarray(y))
        return loss


def report(out):
    paths = sorted(out.glob("deployment_*.json"))
    if len(paths) != 12:
        raise ValueError("twelve complete deployment sequences are required")
    streams = [json.loads(path.read_text()) for path in paths]
    if [s["stream"] for s in streams] != list(range(12)) or any(len(s["episodes"]) != 24 for s in streams):
        raise ValueError("incomplete or duplicate deployment sequence")
    windows = dict(source=slice(0, 12), shifted=slice(12, 24), first_four_shifted=slice(12, 16),
                   last_four_shifted=slice(20, 24))
    draws = np.random.default_rng(1801).integers(len(streams), size=(10000, len(streams)))
    def paired(x):
        return dict(mean=float(np.mean(x)), ci95=np.quantile(x[draws].mean(1), [.025, .975]).tolist())

    summary = {"streams": len(streams), "episodes_per_stream": 24, "shift_after": 12, "windows": {}}
    names = (*ARMS, *CONTROLS)
    for window, span in windows.items():
        values = {}
        for name in names:
            metrics = []
            for stream in streams:
                rows = [e["outcomes"][name] for e in stream["episodes"][span]]
                metrics.append([(np.mean([r["success"] for r in rows])),
                                np.mean([abs(r["goal_error_rad"]) for r in rows]),
                                np.mean([(r["forecast"][1] - r["y"][1]) ** 2 for r in rows]),
                                np.mean([r["sensor_loss"] for r in rows]),
                                np.mean([r["positive_arm_work_j"] for r in rows]),
                                np.mean([r["impulse_ns"] for r in rows]),
                                np.mean([r["bilateral"] for r in rows]), np.mean([r["other_contact"] for r in rows]),
                                np.mean([r["success"] and r["other_contact"] == 0 for r in rows])])
            values[name] = np.asarray(metrics)
        keys = ["success", "angle_mae_rad", "terminal_wrist_mse_cm2", "sensor_loss", "arm_work_j",
                "impulse_ns", "bilateral", "other_contact", "clean_success"]
        arms = {n: dict(zip(keys, v.mean(axis=0).tolist())) for n, v in values.items()}
        contrasts = {}
        for left, right in (("joint", "frozen"), ("selector", "frozen"), ("reader", "frozen"),
                            ("joint", "reader"), ("full", "recent"), ("compact", "recent"),
                            ("frozen", "recent"), ("recent", "fixed_feedback"), ("full", "compact"), ("joint", "source_replay")):
            diff = values[left] - values[right]
            contrasts[left + "_minus_" + right] = {k: paired(diff[:, j]) for j, k in enumerate(keys[:4])}
        interaction = values["joint"] - values["reader"] - values["selector"] + values["frozen"]
        contrasts["interaction"] = {k: paired(interaction[:, j]) for j, k in enumerate(keys[:4])}
        oracle = np.array([np.mean([any(e["candidate_success"]) for e in s["episodes"][span]]) for s in streams])
        unchanged = {n: float(np.mean([e["outcomes"][n]["action"] == e["outcomes"]["frozen"]["action"]
                                      for s in streams for e in s["episodes"][span]])) for n in ARMS}
        summary["windows"][window] = dict(arms=arms, paired=contrasts, max_feasible_success=float(oracle.mean()),
                                          same_action_as_frozen=unchanged)
    all_rows = [e for s in streams for e in s["episodes"]]
    summary["audit"] = dict(prefix_bilateral=float(np.mean([e["bilateral_prefix"] for e in all_rows])),
                            prefix_other_contact=float(np.mean([e["other_prefix"] for e in all_rows])),
                            independently_executed_policy_pulls=len(all_rows) * len(names),
                            extra_evaluator_pulls=sum(e["extra_evaluator_branches"] for e in all_rows))
    (out / "online_summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print("shifted goal success", {n: round(v["success"], 3) for n, v in summary["windows"]["shifted"]["arms"].items()})
