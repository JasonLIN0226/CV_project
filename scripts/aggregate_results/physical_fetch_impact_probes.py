"""F1 diagnostic for FetchSlide collision, using training-only physical identification."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_collision as P
from scripts.aggregate_results.physical_fetch_audit import (
    CHECK, OUT, digest, hash_array, intervals, require, same, ties,
)

SENSORS = ("tokens", "endpoint", "motion", "rounded")
BLOCKS = {"friction": (0, 2), "mass": (1, 3), "near": (0, 1), "far": (2, 3)}
SPAN = np.log([.20/.03, 3./1.2])


def crossed(a):
    """Join per-puck rows in simulator order, varying the far profile fastest."""
    require(a.ndim == 4 and a.shape[1:3] == (2, 3), "profile layout")
    return np.concatenate([a[:, 0, np.arange(9)//3], a[:, 1, np.arange(9)%3]], axis=2)


def fixture(history):
    last = history[:, -1]
    return np.stack([last[:, 3]-last[:, 0], last[:, 4]-last[:, 1], last[:, 6]-last[:, 3]-.05], 1)


def features(params, rest):
    """The impact speed fraction and two sliding-range proxies augment log parameters."""
    require(params.ndim == 3 and rest.shape == (len(params), 3) and params.shape[2] == 4,
            "outcome feature shapes")
    mu1, m1, mu2, m2 = np.exp(params).transpose(2, 0, 1)
    f = m1/(m1+m2)
    physical = np.stack([f, f**2/mu2, mu1*rest[:, None, 2]], -1)
    return np.concatenate((params, np.broadcast_to(rest[:, None], physical.shape), physical), axis=-1)


def displacement(cal_history, cal_traces):
    """Use only gripper and active puck x positions relative to this calibration's fixture."""
    puck = np.stack([cal_traces[:, i, ..., 3+3*i]-cal_history[:, i, -1, 3+3*i, None, None, None]
                     for i in range(2)], 1)
    grip = cal_traces[..., 0]-cal_history[:, :, -1, 0, None, None, None]
    return np.stack([puck, grip], -1)


def sensor_features(paths, cuts, kind):
    end = paths[..., -1, 0]
    if kind == "tokens":
        return (end[..., None] >= cuts).sum(-1)[..., None]
    if kind == "endpoint":
        return end[..., None]
    require(kind in ("motion", "rounded"), "sensor")
    if kind == "rounded":
        paths = np.rint(paths*1000)/1000
    velocity = np.diff(paths, axis=-2, prepend=np.zeros_like(paths[..., :1, :]))/.04
    x, v = paths[..., 0], velocity[..., 0]
    glide = x[..., -1]-x[..., 9]
    decel = (v[..., 9]**2-v[..., -1]**2)/(2*9.81*np.maximum(glide, .001))
    summary = np.stack([x[..., -1], x[..., 9], v.max(-1), glide, decel, paths[..., -1, 1]], -1)
    return np.concatenate((paths.reshape(*end.shape, -1), velocity.reshape(*end.shape, -1), summary), -1)


def presence(order, n):
    require(0 <= n <= 16 and order.shape[1] == 16, "probe count")
    CHECK(np.sort(order, 1), np.tile(np.arange(16), (len(order), 1)))
    mask = np.zeros((len(order), 16), bool)
    np.put_along_axis(mask, order[:, :n], True, 1)
    return mask.reshape(-1, 2, 8)


def panel(measurement, mask):
    require(measurement.shape[:-1] == mask.shape, "mask layout")
    data = np.where(mask[..., None], measurement, 0.)
    return np.concatenate([mask, data.reshape(*mask.shape[:-1], -1)], -1)


def training_design(rows):
    rng = np.random.default_rng(615)
    order = np.stack([rng.permutation(16) for _ in range(rows*12)])
    partial = presence(order, 8)[:, 0].reshape(rows, 12, 8)
    return np.concatenate([partial, np.ones((rows, 1, 8), bool)], 1)


def fit_inverse(train, labels):
    from sklearn.ensemble import ExtraTreesRegressor

    x, y = train.reshape(-1, 8, train.shape[-1]), labels.reshape(-1, 2)
    masks = training_design(len(x))
    z = panel(np.broadcast_to(x[:, None], (*masks.shape, x.shape[-1])), masks)
    model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=2, max_features="sqrt",
                                n_jobs=1, random_state=614)
    model.fit(z.reshape(-1, z.shape[-1]), y.repeat(masks.shape[1], 0))
    return model, y.mean(0)


def infer(inverse, measurement, mask):
    model, mean = inverse
    valid = np.broadcast_to(mask[:, :, None], measurement.shape[:-1])
    x = panel(measurement, valid)
    result = model.predict(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], 2)
    result[~valid.any(-1)] = mean
    return result


def fit_outcome(params, rest, success):
    from sklearn.ensemble import ExtraTreesRegressor

    x = features(params, rest)
    y = success.reshape(-1, 80)
    return ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1.,
                               n_jobs=1, random_state=613).fit(x.reshape(len(y), -1), y.astype(float))


def forecast(model, params, rest):
    x = features(params, rest)
    return model.predict(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:2], 16, 5)


def marginal(model, rest, draws, visible=None, block=None):
    n = len(rest)
    if block is None:
        prior = np.broadcast_to(draws, (n, *draws.shape))
        return forecast(model, prior, rest).mean(1, keepdims=True).repeat(9, 1)
    columns = list(BLOCKS[block])
    prior = np.broadcast_to(draws, (n, 9, *draws.shape)).copy()
    prior[..., columns] = visible[:, :, None, columns]
    f = forecast(model, prior.reshape(n, -1, 4), rest)
    return f.reshape(n, 9, len(draws), 16, 5).mean(2)


def substitute(estimate, truth, block):
    result = estimate.copy()
    cols = list(BLOCKS[block])
    result[..., cols] = truth[..., cols]
    return result


def evaluate(y, p):
    require(y.shape == p.shape and np.isfinite(p).all(), "forecast shape or finiteness")
    action = p.argmax(2)
    achieved = np.take_along_axis(y, action[:, :, None], 2)[:, :, 0]
    return achieved.mean((1, 2)), ((p-y)**2).mean((1, 2, 3)), action


def identification(truth, estimate):
    error = estimate-truth
    norm = np.abs(error)/SPAN
    denom = ((truth-truth.mean((0, 1, 2)))**2).sum((0, 1, 2))
    return dict(r2=(1-(error**2).sum((0, 1, 2))/denom).tolist(),
                mae=np.abs(np.exp(estimate)-np.exp(truth)).mean((0, 1, 2)).tolist(),
                log_span_mae=norm.mean((0, 1, 2)).tolist(),
                log_span_by_object=norm.mean((0, 2)).tolist())


def paired(raw):
    metrics = P.C.summarize(raw)
    intervals(metrics, raw)
    return metrics


def run():
    import sklearn

    a, b = (P.read(split) for split in ("train", "dev"))
    CHECK(a["seed"], np.arange(25100, 25196))
    CHECK(b["seed"], np.arange(25300, 25348))
    train, dev = (displacement(d["cal_history"], d["cal_traces"]) for d in (a, b))
    for d, path in ((a, train), (b, dev)):
        CHECK(path[..., -1, 0], P.probes(d))
        require(d["success"].shape == (len(path), 9, 16, 5), "collision layout")
    cuts = np.quantile(train[..., -1, 0].reshape(-1, 8), np.arange(1, 16)/16, axis=0).T
    train_log = np.log(a["profiles"])
    truth_log = np.log(b["profiles"])
    train_pair, true_pair = crossed(train_log), crossed(truth_log)
    rest = fixture(b["history"])
    y = b["success"]
    t0 = perf_counter()
    outcome = fit_outcome(train_pair, fixture(a["history"]), a["success"])
    seconds = dict(outcome_fit=perf_counter()-t0)
    raw, actions = {}, {}

    def score(key, p):
        achieved, brier, selected = evaluate(y, p)
        raw[key], raw[key+"_brier"] = achieved, brier
        actions[key] = dict(decisions=selected.tolist(), forecast_sha256=hash_array(p))

    prior = train_pair.reshape(-1, 4)
    t0 = perf_counter()
    score("recent", marginal(outcome, rest, prior))
    score("private", forecast(outcome, true_pair, rest))
    score("constant", np.broadcast_to(a["success"].mean((0, 1)), y.shape))
    draws = np.random.default_rng(616).choice(len(prior), size=64, replace=False)
    for block in BLOCKS:
        score("only_"+block, marginal(outcome, rest, prior[draws], true_pair, block))
        raw["only_"+block+"_gain"] = raw["only_"+block]-raw["recent"]
    seconds["private_and_recent"] = perf_counter()-t0
    t = ties(y)
    ceiling = y.any(2).mean((1, 2))
    same(ceiling, t["ceiling"])
    raw.update(ceiling=ceiling, common=t["best_common"],
               private_gain=raw["private"]-raw["recent"],
               ceiling_gap=ceiling-raw["private"])
    diagnostics, masks = {}, {}
    for n in (8, 16):
        masks[n] = presence(b["order"], n)
        CHECK(masks[n].sum((1, 2)), np.full(len(y), n))
    for sensor in SENSORS:
        t0 = perf_counter()
        observed = sensor_features(dev, cuts, sensor)
        training = sensor_features(train, cuts, sensor)
        if sensor == "tokens":
            for n in (8, 16):
                bins, stream, _ = P.inputs(a, b, n)
                CHECK(crossed(observed[..., 0]).reshape(len(bins), 16), bins)
                present = np.zeros_like(bins, bool)
                np.put_along_axis(present, stream//16, True, 1)
                CHECK(present, masks[n].reshape(-1, 16).repeat(9, 0))
        inverse = fit_inverse(training, train_log)
        seconds[sensor+"_fit"] = perf_counter()-t0
        for n, mask in masks.items():
            key = f"{sensor}_{n}"
            t0 = perf_counter()
            estimate = infer(inverse, observed, mask)
            params = crossed(estimate)
            score(key, forecast(outcome, params, rest))
            seconds[key+"_inference"] = perf_counter()-t0
            diagnostics[key] = dict(**identification(truth_log, estimate),
                                    estimated_log_parameters=estimate.tolist())
            for i, name in enumerate(("friction", "mass")):
                raw[key+"_error_"+name] = np.abs(estimate-truth_log)[..., i].mean((1, 2))/SPAN[i]
            raw[key+"_gain"] = raw[key]-raw["recent"]
            raw[key+"_private_gap"] = raw["private"]-raw[key]
            raw[key+"_versus_constant"] = raw[key]-raw["constant"]
            raw[key+"_versus_tokens"] = raw[key]-raw[f"tokens_{n}"]
            for block in BLOCKS:
                fixed = key+"_correct_"+block
                score(fixed, forecast(outcome, substitute(params, true_pair, block), rest))
                raw[fixed+"_gain"] = raw[fixed]-raw[key]
        raw[sensor+"_density_gain"] = raw[sensor+"_16"]-raw[sensor+"_8"]
    for n in (8, 16):
        raw[f"motion_{n}_versus_endpoint"] = raw[f"motion_{n}"]-raw[f"endpoint_{n}"]
        raw[f"motion_{n}_versus_rounded"] = raw[f"motion_{n}"]-raw[f"rounded_{n}"]
    for log in actions.values():
        decision = np.asarray(log["decisions"]).reshape(-1, 5)
        require(decision.shape == (len(y)*9, 5) and decision.min() >= 0 and decision.max() < 16,
                "invalid actions")
    for k, log in actions.items():
        same(P.scores(y.reshape(-1, 16, 5), np.asarray(log["decisions"]).reshape(-1, 5)), raw[k])
        require((raw[k] <= raw["ceiling"]).all(), "above physical ceiling")
    paths = [Path(__file__), Path(P.__file__), OUT/"collision.md", OUT/"impact_probes.md",
             OUT/"collision_train.json", OUT/"collision_dev.json"]
    return dict(metrics=paired(raw), actions=actions, diagnostics=diagnostics, seconds=seconds,
                numpy=np.__version__, sklearn=sklearn.__version__, cuts=cuts.tolist(),
                hashes={path.name: digest(path) for path in paths}, draws=draws.tolist(),
                mask_counts={n: np.bincount(mask.sum(-1).ravel(), minlength=9).tolist()
                             for n, mask in masks.items()},
                contact=b["contacts"].mean((0, 1, 2)).tolist())


def render(r):
    metrics = r["metrics"]
    names = {"tokens": "Tokens", "endpoint": "Endpoint", "motion": "Motion", "rounded": "Motion at 1 mm"}

    def pct(key):
        return f'{metrics[key]["mean"]*100:.2f}'

    def ci(key):
        z = metrics[key]
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*t for t in (z["mean"], *z["ci"])))

    def direction(key):
        low, high = metrics[key]["ci"]
        if low > 0:
            return "positive throughout its paired interval"
        if high < 0:
            return "negative throughout its paired interval"
        return "uncertain in sign"

    lines = [
        "# FetchSlide collision · diagnostic of calibration and planning", "",
        "[Design](impact_probes.md) · [Scores, actions and estimates](impact_probes.json) · "
        "[Joint task](collision.md)", "",
        f'The primary eight-probe gain over the resting fixture was **{ci("tokens_8_gain")} pp** '
        f'from tokens and **{ci("motion_8_gain")} pp** from motion. The paired improvement from '
        f'motion over tokens was {ci("motion_8_versus_tokens")} pp, {direction("motion_8_versus_tokens")}. '
        f'Even with both true profiles, the remaining gap to the physical menu ceiling was '
        f'{ci("ceiling_gap")} pp.', "",
        "All parameter inputs go to one frozen outcome model trained on the 96 training fixtures. "
        "Its inputs include the visible resting geometry, an addition to the primary fixed-prior screen. "
        "Single-puck identification also uses training physics labels. Each of the 48 independent "
        "development fixtures has nine profile pairs, 16 possible commands and five late goals. "
        "This is an unbounded F1 diagnostic. No selection policy was trained.",
        "", "## What could be gained by knowing the physical parameters?", "",
        "| Information available | Success (%) | Gain over recent (pp) |",
        "|---|---:|---:|",
        f'| Constant training prior, no fixture | {ci("constant")} | — |',
        f'| Recent fixture only | {ci("recent")} | — |']
    for block, title in zip(BLOCKS, ("Both frictions", "Both masses", "Near profile", "Far profile")):
        lines.append(f'| {title} | {ci("only_"+block)} | {ci("only_"+block+"_gain")} |')
    lines.extend([f'| Both complete profiles | {ci("private")} | {ci("private_gain")} |',
                  f'| Physical menu ceiling | {ci("ceiling")} | — |', "",
                  "Recent averages predictions over all training pairs. The four partial-information rows "
                  "average over 64 fixed training draws for missing quantities. The constant prior and "
                  "the physical ceiling are separate reference scores. The ceiling picks the best physical "
                  "command for each goal using the archived outcomes.",
                  "", "## Identification and action success", "",
                  "Errors are mean absolute log-parameter errors divided by the log-range of the specified "
                  "parameter, reported as percentages. A lower value means better recovery. Each physical "
                  "profile counts once in the error, irrespective of how often it occurs in joint launches.",
                  "", "| Probes | Sensor | Friction error (%) | Mass error (%) | Success (%) | Gain over recent (pp) |",
                  "|---:|---|---:|---:|---:|---:|"])
    for n in (8, 16):
        for sensor, title in names.items():
            k = f"{sensor}_{n}"
            lines.append(f'| {n} | {title} | {pct(k+"_error_friction")} | {pct(k+"_error_mass")} | '
                         f'{ci(k)} | {ci(k+"_gain")} |')
    lines.extend(["", "The endpoint retains the final forward displacement at full precision. Motion includes "
                  "active-puck and gripper x trajectories, finite differences and a sliding deceleration "
                  "proxy. Rounding applies to each relative displacement before derivatives. "
                  f'At eight probes full-precision motion minus the endpoint was '
                  f'{ci("motion_8_versus_endpoint")} pp. Motion minus rounded motion was '
                  f'{ci("motion_8_versus_rounded")} pp.',
                  "", "## What if one block of estimates were corrected?", "",
                  "Each entry is the paired change in success (pp) when the specified block is privately "
                  "replaced with its truth and other estimates stay fixed.",
                  "", "| Probes | Sensor | Frictions | Masses | Near profile | Far profile |",
                  "|---:|---|---:|---:|---:|---:|"])
    for n in (8, 16):
        for sensor, title in names.items():
            values = (ci(f"{sensor}_{n}_correct_{block}_gain") for block in BLOCKS)
            lines.append(f"| {n} | {title} | "+" | ".join(values)+" |")
    pair, far, near = r["contact"]
    lines.extend(["", "These corrections can break error correlations. Mass and friction were sampled as a "
                  "profile within each puck. Corrections describe the fitted model's sensitivity and cannot "
                  "identify the causal effect of changing one physical constant.", "",
                  f"Across all development commands, puck–puck impact occurred in {pair*100:.2f}%, "
                  f"direct robot contact with the far puck in {far*100:.2f}% and with the near puck in "
                  f"{near*100:.2f}%. Brackets give 95% percentile intervals from 20,000 whole-fixture "
                  "bootstrap draws with seed 191223, holding training and model choices fixed.",
                  "", "## Reproduce from the repository root", "", "```sh",
                  "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                  "/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_impact_probes.py",
                  "```", ""])
    return "\n".join(lines)


def main():
    receipt = run()
    report = render(receipt)
    path = OUT/"impact_probes.json"
    if path.exists():
        old = json.loads(path.read_text())
        new = json.loads(json.dumps(receipt, allow_nan=False))
        for item in (old, new):
            item.pop("seconds")
        require(old == new, "changed impact diagnostic")
    else:
        with path.open("x") as handle:
            json.dump(receipt, handle, allow_nan=False)
    path = OUT/"impact_probes_report.md"
    if path.exists():
        require(path.read_text() == report, "changed report")
    else:
        with path.open("x") as handle:
            handle.write(report)
    print(report)


if __name__ == "__main__":
    main()
