"""Post hoc input-resolution study. The primary analysis and archive stay frozen."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import physical_fetch_impact_probes as I
from scripts.aggregate_results.physical_fetch_audit import CHECK, OUT, digest, hash_array, read, require


SENSORS = {
    "motion": ("Both, simulator precision", (0., 0.)),
    "rounded": ("Both, 1 mm", (1., 1.)),
    "puck": ("Puck only", (0., None)),
    "gripper": ("Gripper only", (None, 0.)),
    "fine": ("Both, 0.1 mm", (.1, .1)),
    "half": ("Both, 0.5 mm", (.5, .5)),
    "coarse_puck": ("Puck at 1 mm, gripper precise", (1., 0.)),
    "coarse_grip": ("Gripper at 1 mm, puck precise", (0., 1.)),
}


def transform(measurement, resolution):
    paths = measurement.copy()
    for i, step in enumerate(resolution):
        if step is None:
            paths[..., i] = 0.
        elif step:
            units = 1000/step
            paths[..., i] = np.rint(paths[..., i]*units)/units
    return I.sensor_features(paths, None, "motion")


def run():
    archived = read("impact_probes")
    for path in (Path(I.__file__), Path(I.P.__file__), OUT/"collision.md", OUT/"impact_probes.md",
                 OUT/"collision_train.json", OUT/"collision_dev.json"):
        require(digest(path) == archived["hashes"][path.name], "primary input drift")
    a, b = (I.P.read(split) for split in ("train", "dev"))
    paths = [I.displacement(d["cal_history"], d["cal_traces"]) for d in (a, b)]
    mask = I.presence(b["order"], 8)
    train, truth = np.log(a["profiles"]), np.log(b["profiles"])
    pair = I.crossed(truth)
    rest = I.fixture(b["history"])
    y = b["success"]
    model = I.fit_outcome(I.crossed(train), I.fixture(a["history"]), a["success"])
    p = I.forecast(model, pair, rest)
    require(hash_array(p) == archived["actions"]["private"]["forecast_sha256"], "outcome model drift")
    raw = {"recent": np.array(archived["metrics"]["recent"]["families"])}
    controls = {}
    for name, (_, resolution) in SENSORS.items():
        x, z = (transform(d, resolution) for d in paths)
        estimate = I.infer(I.fit_inverse(x, train), z, mask)
        params = I.crossed(estimate)
        p = I.forecast(model, params, rest)
        observed, loss, actions = I.evaluate(y, p)
        if name in ("motion", "rounded"):
            saved = archived["actions"][name+"_8"]
            require(hash_array(p) == saved["forecast_sha256"], "changed primary prediction")
            CHECK(saved["decisions"], actions)
            CHECK(archived["diagnostics"][name+"_8"]["estimated_log_parameters"], estimate)
        controls[name] = dict(resolution=resolution, **I.identification(truth, estimate),
                              decisions=actions.tolist(), forecast_sha256=hash_array(p))
        corrected = I.forecast(model, I.substitute(params, pair, "mass"), rest)
        raw[name] = observed
        raw[name+"_brier"] = loss
        raw[name+"_gain"] = observed-raw["recent"]
        raw[name+"_minus_motion"] = observed-raw["motion"]
        raw[name+"_mass_fix"] = I.evaluate(y, corrected)[0]-observed
    for x, z in (("coarse_puck", "rounded"), ("coarse_grip", "rounded"), ("fine", "rounded"),
                 ("half", "rounded"), ("puck", "gripper")):
        raw[x+"_minus_"+z] = raw[x]-raw[z]
    return dict(metrics=I.paired(raw), diagnostics=controls, primary=digest(OUT/"impact_probes.json"),
                protocol=digest(OUT/"impact_probes_sensitivity.md"), source=digest(__file__))


def render(receipt):
    def ci(k):
        z = receipt["metrics"][k]
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*x for x in (z["mean"], *z["ci"])))

    lines = ["# FetchSlide · where precision matters", "",
             "Post hoc [sensor check](impact_probes_sensitivity.md) on the same 48 development fixtures. "
             "The original eight-probe forecast and both primary motion estimates reproduced exactly. "
             "Every row uses the same frozen decision model with visible fixture and a separately fitted "
             "inverse model. The sensors vary only in their forward displacement histories.",
             "", "## Identification and task success", "",
             "| Measurements | Friction MAE | Mass MAE (kg) | Success (%) | Gain over recent (pp) | "
             "Gain from correcting masses (pp) |", "|---|---:|---:|---:|---:|---:|"]
    for k, (label, _) in SENSORS.items():
        mu, mass = receipt["diagnostics"][k]["mae"]
        lines.append(f'| {label} | {mu:.4f} | {mass:.3f} | {ci(k)} | {ci(k+"_gain")} | {ci(k+"_mass_fix")} |')
    lines.extend(["", "## Relative to both displacement histories at 1 mm", "",
                  f'Restoring full precision for just the gripper changes success by '
                  f'{ci("coarse_puck_minus_rounded")} pp. Restoring full precision for just the puck '
                  f'changes success by {ci("coarse_grip_minus_rounded")} pp. Rounding both to 0.1 mm '
                  f'or 0.5 mm changes success by {ci("fine_minus_rounded")} pp or '
                  f'{ci("half_minus_rounded")} pp, respectively.',
                  "", "Brackets give 95% intervals from 20,000 paired whole-fixture bootstrap samples at seed "
                  "191223. The rounding intervention does not model stochastic noise or imply a real sensor "
                  "requirement. No selector was trained. [Receipt](impact_probes_sensitivity.json)",
                  "", "```sh", "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                  "/private/tmp/cvwm-fetch-env/bin/python -B runs/physical_fetch_20261213/impact_probes_sensitivity.py",
                  "```", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    result = run()
    report = render(result)
    outputs = {"impact_probes_sensitivity.json": json.dumps(result, allow_nan=False),
               "impact_probes_sensitivity_report.md": report}
    for filename, content in outputs.items():
        path = OUT/filename
        if path.exists():
            require(path.read_text() == content, "changed sensitivity analysis")
        else:
            with path.open("x") as handle:
                handle.write(content)
    print(report)
