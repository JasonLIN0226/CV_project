"""A byte-matched sparse calibration control for the FetchSlide collision diagnostic."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_impact_probes as I
from scripts.aggregate_results.physical_fetch_audit import (
    CHECK, OUT, digest, hash_array, read, require, same,
)


FORMATS = {
    "f64": ("<f8", None, "Simulator"),
    "f32": ("<f4", None, "Float32"),
    "fine": ("<i2", 10000, "0.1 mm"),
    "rounded": ("<i2", 1000, "1 mm"),
}
GRIPPER = np.arange(3, 11)
PUCK = np.array([5, 10, 16, 26])
ARMS = ("full", "thin", "interpolated", "frozen")


def storage(fmt, thin):
    dtype = np.dtype([("tag", "u1"), ("data", FORMATS[fmt][0], (12 if thin else 52,))], align=False)
    require(dtype.itemsize == 1+(12 if thin else 52)*np.dtype(FORMATS[fmt][0]).itemsize, "padding")
    return dtype


def encode(x, fmt):
    dt, scale, _ = FORMATS[fmt]
    require(np.isfinite(x).all(), "nonfinite displacement")
    if scale:
        x = np.rint(x*scale)
        info = np.iinfo(dt)
        require(x.min() >= info.min and x.max() <= info.max, "int16 overflow")
    out = x.astype(dt)
    require(np.isfinite(out).all(), "float overflow")
    return out


def decode(x, fmt):
    dt, scale, _ = FORMATS[fmt]
    require(x.dtype == np.dtype(dt), "wrong storage precision")
    return x.astype(float)/(scale or 1)


def samples(paths, thin):
    require(paths.shape[-2:] == (26, 2), "expected puck and gripper displacement")
    if thin:
        return np.concatenate((paths[..., GRIPPER-1, 1], paths[..., PUCK-1, 0]), -1)
    return paths.reshape(*paths.shape[:-2], 52)


def pack(paths, order, fmt, thin=True):
    """Replay the fixed observation sequence for all crossed profiles in arrival order."""
    require(order.shape == (len(paths), 8) and order.dtype.kind in "iu" and order.min() >= 0
            and order.max() < 16 and (np.diff(np.sort(order, 1), axis=1) > 0).all(), "invalid address")
    n = len(paths)
    records = np.empty((n, 9, 8), dtype=storage(fmt, thin))
    fixtures = np.arange(n)[:, None]
    for step, tag in enumerate(order.T):
        obj = tag[:, None]//8
        speed = tag[:, None] % 8
        profile = np.where(obj == 0, np.arange(9)//3, np.arange(9) % 3)
        incoming = paths[fixtures, obj, profile, speed]
        records["tag"][..., step] = tag[:, None]
        records["data"][..., step, :] = encode(samples(incoming, thin), fmt)
    return records.view(np.uint8).reshape(n*9, -1)


def unpack(buffer, fmt, thin=True):
    """Reconstruct observed commands solely from serialized state at the decision."""
    dtype = storage(fmt, thin)
    require(buffer.dtype == np.uint8 and buffer.shape == (len(buffer), 8*dtype.itemsize),
            "invalid record size")
    rec = np.ascontiguousarray(buffer).view(dtype)
    tag = rec["tag"]
    require((tag < 16).all() and (np.diff(np.sort(tag, 1), axis=1) > 0).all(), "invalid tags")
    x = decode(rec["data"], fmt)
    n = len(rec)
    table = np.zeros((n, 16, x.shape[-1]))
    mask = np.zeros((n, 16), bool)
    rows = np.arange(n)[:, None]
    table[rows, tag] = x
    mask[rows, tag] = True
    return table.reshape(n, 2, 8, -1), mask.reshape(n, 2, 8)


def interpolate(x):
    require(x.shape[-1] == 12, "expected sparse samples")
    result = np.empty((*x.shape[:-1], 26, 2))
    for ch, times, v in ((0, PUCK, x[..., 8:]), (1, GRIPPER, x[..., :8])):
        last = 0
        prev = np.zeros(x.shape[:-1])
        for i, time in enumerate(times):
            value = v[..., i]
            alpha = np.arange(1, time-last+1)/(time-last)
            result[..., last:time, ch] = prev[..., None]*(1-alpha)+value[..., None]*alpha
            prev, last = value, time
        result[..., last:, ch] = prev[..., None]
    return result


def represent(x, arm):
    if arm == "thin":
        require(x.shape[-1] == 12, "sparse features")
        return x
    if arm == "full":
        paths = x.reshape(*x.shape[:-1], 26, 2)
    elif arm in ("interpolated", "frozen"):
        paths = interpolate(x)
    else:
        raise ValueError(arm)
    return I.sensor_features(paths, None, "motion")


def recover(log_pair):
    """Check each estimate depends only on its own puck and compress duplicate scores."""
    grid = log_pair.reshape(-1, 3, 3, 2, 2)
    result = np.stack((grid[:, :, 0, 0], grid[:, 0, :, 1]), 1)
    CHECK(I.crossed(result), log_pair)
    return result


def screen(fmt, paths, a, b, outcome, references, common):
    start, test = paths
    n = len(b["seed"])
    y = b["success"]
    prior, sensitivity = references
    train_label, truth = np.log(a["profiles"]), np.log(b["profiles"])
    fixture = I.fixture(b["history"])
    raw = dict(common)
    timing, packed, log = {}, {}, {}
    cap = 2*storage(fmt, False).itemsize
    for sparse, name in ((False, "full"), (True, "thin")):
        step = perf_counter()
        state = pack(test, b["order"][:, :8], fmt, sparse)
        timing[name+"_write_s"] = perf_counter()-step
        size = state.nbytes//len(state)
        require((size <= cap) == sparse, "memory budget")
        packed[name] = dict(state_sha256=hash_array(state), per_profile_bytes=size)
        if sparse:
            sparse_state = state
        else:
            full_state = state
    for arm in ARMS:
        sparse = arm != "full"
        if arm != "frozen":
            step = perf_counter()
            training = decode(encode(samples(start, sparse), fmt), fmt)
            features = represent(training, arm)
            inverse = I.fit_inverse(features, train_label)
            timing[arm+"_fit_s"] = perf_counter()-step
            if arm == "full":
                full_inverse = inverse
        else:
            inverse = full_inverse
        step = perf_counter()
        values, mask = unpack(sparse_state if sparse else full_state, fmt, sparse)
        observed = represent(values, arm)
        estimate = I.infer(inverse, observed[:, :, None], mask)
        pair = estimate.reshape(n, 9, 4)
        forecast = I.forecast(outcome, pair, fixture)
        selected = forecast.argmax(2)
        timing[arm+"_decision_s"] = perf_counter()-step
        CHECK(mask, I.presence(b["order"], 8).repeat(9, 0))
        profiles = recover(pair)
        score, loss, action = I.evaluate(y, forecast)
        CHECK(action, selected)
        require((score <= common["ceiling"]).all(), "above physical ceiling")
        raw[arm], raw[arm+"_brier"] = score, loss
        raw[arm+"_gain"] = score-common["recent"]
        raw["ceiling_minus_"+arm] = common["ceiling"]-score
        raw["private_minus_"+arm] = common["private"]-score
        raw[arm+"_minus_full"] = score-raw["full"]
        log[arm] = dict(estimated_log_parameters=profiles.tolist(), decisions=action.tolist(),
                        forecast_sha256=hash_array(forecast), **I.identification(truth, profiles))
        if arm == "full" and fmt != "f32":
            if fmt == "fine":
                saved = sensitivity["diagnostics"]["fine"]
            else:
                key = "motion_8" if fmt == "f64" else "rounded_8"
                saved = prior["actions"][key]
                CHECK(prior["diagnostics"][key]["estimated_log_parameters"], profiles)
            CHECK(saved["decisions"], selected)
            require(hash_array(forecast) == saved["forecast_sha256"], "original full forecast drift")
    raw["thin_recovery_excess"] = raw["thin_gain"]-.7*raw["full_gain"]
    raw["thin_minus_interpolated"] = raw["thin"]-raw["interpolated"]
    return dict(cap=cap, packed=packed, metrics=I.paired(raw), log=log, seconds=timing)


def run():
    import sklearn

    prior, sensitivity = read("impact_probes"), read("impact_probes_sensitivity")
    files = [Path(I.__file__), Path(I.P.__file__), OUT/"collision.md", OUT/"impact_probes.md",
             OUT/"collision_train.json", OUT/"collision_dev.json"]
    for path in files:
        require(prior["hashes"][path.name] == digest(path), "primary archive drift")
    require(sensitivity["primary"] == digest(OUT/"impact_probes.json"), "resolution archive drift")
    a, b = (I.P.read(s) for s in ("train", "dev"))
    CHECK(a["seed"], np.arange(25100, 25196))
    CHECK(b["seed"], np.arange(25300, 25348))
    paths = [I.displacement(d["cal_history"], d["cal_traces"]) for d in (a, b)]
    train, dev = (I.crossed(np.log(d["profiles"])) for d in (a, b))
    rest = I.fixture(b["history"])
    outcome = I.fit_outcome(train, I.fixture(a["history"]), a["success"])
    y = b["success"]
    common = {"ceiling": y.any(2).mean((1, 2))}
    for key, p in (("recent", I.marginal(outcome, rest, train.reshape(-1, 4))),
                   ("private", I.forecast(outcome, dev, rest))):
        require(hash_array(p) == prior["actions"][key]["forecast_sha256"], "common model changed")
        common[key], _, selected = I.evaluate(y, p)
        CHECK(selected, prior["actions"][key]["decisions"])
    for key, v in common.items():
        same(v, prior["metrics"][key]["families"])
    results = {}
    for fmt in FORMATS:
        r = results[fmt] = screen(fmt, paths, a, b, outcome, (prior, sensitivity), common)
        print(fmt, {k: round(r["metrics"][k]["mean"]*100, 2) for k in (*ARMS, "ceiling_minus_thin")},
              flush=True)
    files.extend([Path(__file__), OUT/"thin.md", OUT/"impact_probes.json", OUT/"impact_probes_sensitivity.json"])
    return dict(results=results, numpy=np.__version__, sklearn=sklearn.__version__,
                hashes={p.name: digest(p) for p in files})


def render(receipt):
    results = receipt["results"]

    def pct(r, key):
        return f'{100*r["metrics"][key]["mean"]:.2f}'

    def ci(r, key):
        v = r["metrics"][key]
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*q for q in (v["mean"], *v["ci"])))

    first = results["f64"]
    lines = [
        "# FetchSlide collision · fixed samples across all eight trials", "",
        "Keeping 12 fixed displacements per trial preserved virtually all observed success at both rounded "
        "precisions. With simulator or float32 storage, even a controller allowed to inspect all physical "
        f'outcomes could improve over this control by only **{pct(first, "ceiling_minus_thin")} points** '
        "on these development fixtures. That falls below the 10-point E3 requirement.",
        "", "[Protocol](thin.md) · [Scores, action logs and byte hashes](thin.json) · "
        "[Original motion study](impact_probes_report.md)", "",
        "## What fits", "",
        "Each retained record stores one byte for object and speed plus eight gripper displacements at "
        "ticks 3–10 and four puck displacements at ticks 5, 10, 16 and 26. The packed records are the "
        "only persistent history. At decision time they reconstruct a mask and values for physics "
        "estimation. The current resting fixture remains visible. Every arm uses the same outcome "
        "model and planner. The fixed sampling rule uses no goal or hidden state.",
        "", "| Format | Two-trial limit (B) | Eight sparse (B) | Eight complete (B) | Full success (%) | "
        "Sparse success (%) | Sparse − full (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for fmt, r in results.items():
        packed = r["packed"]
        lines.append(f'| {FORMATS[fmt][2]} | {r["cap"]} | {packed["thin"]["per_profile_bytes"]} | '
                     f'{packed["full"]["per_profile_bytes"]} | {pct(r, "full")} | {pct(r, "thin")} | '
                     f'{ci(r, "thin_minus_full")} |')
    lines.extend(["", "The complete-history reference uses 52 numeric values per trial. Each comparison "
                  "uses its own native byte limit. Float32 conversion applies to relative displacement "
                  "before deriving features. Integer storage uses signed 16-bit counts.",
                  "", "## Could another policy clear the development margin?", "",
                  f'The recent reference achieved {pct(first, "recent")}%, the same model with true '
                  f'profiles achieved {pct(first, "private")}%, and choosing the best archived command '
                  f'for every goal achieved {pct(first, "ceiling")}%. Only the last is a hard ceiling '
                  "within the fixed command set.",
                  "", "| Format | Full − recent (pp) | Sparse − recent (pp) | True profiles − sparse (pp) | "
                  "Physical ceiling − sparse (pp) |", "|---|---:|---:|---:|---:|"])
    for fmt, r in results.items():
        lines.append(f'| {FORMATS[fmt][2]} | {ci(r, "full_gain")} | {ci(r, "thin_gain")} | '
                     f'{ci(r, "private_minus_thin")} | {ci(r, "ceiling_minus_thin")} |')
    lines.extend(["", "At 1 mm the full-history point estimate misses the 15-point gain over recent. "
                  "At 0.1 mm full history passes that point threshold and the ceiling leaves room for "
                  "10 points. The ceiling assumes the answer is known in advance. It offers no evidence "
                  "that a causal policy can attain that score. These checks alone cannot qualify the task.",
                  "", "## Calibration and inference", "",
                  "The primary sparse inverse learns from the 12 retained values with the original training "
                  "labels, masks, fitting procedure and seed. The interpolated sensitivity reconstructs "
                  "the 26-tick trajectory before applying the original feature extractor. The refitted "
                  "and untouched inverse columns distinguish recalibration from reuse of the original "
                  "full-history estimator. All four arms share the same frozen final outcome model.",
                  "", "| Format | Sparse friction MAE | Sparse mass MAE (kg) | Interpolated, refitted (%) | "
                  "Interpolated, untouched (%) | Sparse write (µs) | Sparse decision (µs) | Full decision (µs) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for fmt, r in results.items():
        mu, mass = r["log"]["thin"]["mae"]
        duration = [1e6*r["seconds"][key]/432 for key in ("thin_write_s", "thin_decision_s", "full_decision_s")]
        lines.append(f'| {FORMATS[fmt][2]} | {mu:.4f} | {mass:.3f} | {pct(r, "interpolated")} | '
                     f'{pct(r, "frozen")} | '+" | ".join(f"{s:.1f}" for s in duration)+" |")
    lines.extend(["", "Timings are local CPU batch times divided by 432 profiles. Decisions include decoding, "
                  "inverse estimation and scoring all 16 commands for all five goals. The JSON separates "
                  "training, packing and decision time. Fitted models are held fixed for the paired "
                  "intervals, which resample 48 whole fixtures 20,000 times at seed 191223.",
                  "", "Sampling times followed an exploratory check on these same development fixtures. "
                  "The estimation models use privileged training labels. These controls make no independent "
                  "validation or selector-learning claim.", "", "## Reproduce", "", "```sh",
                  "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                  "/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_thin.py",
                  "```", ""])
    return "\n".join(lines)


def main():
    result = run()
    path = OUT/"thin.json"
    if path.exists():
        previous = read("thin")
        new = json.loads(json.dumps(result, allow_nan=False))
        for fmt in FORMATS:
            new["results"][fmt]["seconds"] = previous["results"][fmt]["seconds"]
        require(previous == new, "changed sparse control")
        result = previous
    else:
        with path.open("x") as handle:
            json.dump(result, handle, allow_nan=False)
    report = render(result)
    path = OUT/"thin_report.md"
    if path.exists():
        require(report == path.read_text(), "changed report")
    else:
        with path.open("x") as handle:
            handle.write(report)
    print(report)


if __name__ == "__main__":
    main()
