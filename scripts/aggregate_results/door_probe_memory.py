"""Test if one stored camera response selects useful feedback gains on new door placements."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(physics, camera):
    for key in ("simulator", "seed", "placements", "pulses_nm", "probe_nm",
                "duration_seconds", "target_displacement_rad"):
        if camera[key] != physics[key]:
            raise ValueError(f"Unmatched runs: {key}")
    placements = physics["placements"]
    dev_count = physics["recent_angle_feedback"]["tune_placements"]
    row_keys = ("placement", "friction", "damping")
    def keys(records):
        return [tuple(row[key] for key in row_keys) for row in records]
    if keys(physics["rows"]) != keys(camera["rows"]):
        raise ValueError("Physics and images have different interventions")
    np.testing.assert_allclose([r["displacement_rad"] for r in physics["rows"]],
                               [r["displacement_rad"] for r in camera["rows"]], atol=1e-10, rtol=0)
    signature = np.array([r["probe_rgb_mean_absolute_change"] for r in camera["rows"]]).reshape(placements, -1)
    feedback = physics["recent_angle_feedback"]
    gains = feedback["gain_grid"]
    actual = np.array([r["feedback_displacement_rad"] for r in physics["rows"]])
    errors = (actual.reshape(placements, -1, len(gains)) - physics["target_displacement_rad"]) ** 2
    history_cost = []
    for visual_change, cost in zip(signature[dev_count:].flat, errors[dev_count:].reshape(-1, len(gains))):
        # One nearest camera response from each development placement. All matching uses pixels alone.
        nearest = np.abs(signature[:dev_count] - visual_change).argmin(axis=1)
        predicted_cost = errors[np.arange(dev_count), nearest].mean(axis=0)
        history_cost.append(cost[predicted_cost.argmin()])
    def metrics(loss):
        return dict(rmse_rad=float(np.sqrt(np.mean(loss))),
                    within_002_rad=float(np.mean(np.sqrt(loss) <= 0.02)))
    common_index = errors[:dev_count].mean((0, 1)).argmin()
    common = metrics(errors[dev_count:, :, common_index])
    np.testing.assert_allclose(common["rmse_rad"], feedback["common"]["rmse_rad"])
    return dict(development_placements=dev_count, check_placements=placements-dev_count,
                check_cases=len(history_cost), common=common, one_probe_memory=metrics(history_cost),
                regime_oracle=feedback["regime_oracle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    result = summarize(json.loads((root / "physics.json").read_text()), json.loads((root / "camera.json").read_text()))
    (root / "probe_memory.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
