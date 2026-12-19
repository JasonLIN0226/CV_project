"""Recompute the frozen A6 replication from the public receipts without importing the scorer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs/acquisition_content_replication_20261212"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = ROOT / "replication"
    parent = None
    for step in ("collect", "extract", "cpu_replay"):
        path = folder / (step + ".json")
        receipt = json.loads(path.read_text())
        assert receipt["complete"] and receipt["signature"]["manifest"] == digest(ROOT/"candidate.json")
        assert receipt["details"].get("parent") == parent
        parent = digest(path)
        if step == "collect":
            assert receipt["details"]["accepted"] == list(range(2026960000, 2026960032))
            assert not receipt["details"]["rejected"]
    assert receipt["details"]["seed_pairs"] == [[17, 113], [29, 127], [43, 149]]
    file = folder / "outcomes.json"
    assert digest(file) == receipt["files"]["cpu_replay_outcomes.json"]
    d = json.loads(file.read_text())
    assert d["groups"] == [f"replication_{i//3:03d}" for i in range(96)]
    for i, (a, b) in enumerate(zip(*d["donors"], strict=True)):
        assert sorted([i, a, b]) == list(range((i//3)*3, (i//3)*3+3))
    draws = np.random.default_rng(6121729).integers(0, 32, (20000, 32))
    def interval(x):
        assert x.shape == (32,)
        return [x.mean(), *np.quantile(x[draws].mean(1), [.025, .975])]
    audit = dict(outcome_sha256=digest(file), families=32, paired_seed_count=3)
    for clock, gates in (("terminal", {"A0": .95, "A-empty": .95, "masked": 1., "alternative_sibling": 1.}),
                         ("earlier", {"A0": 1.05})):
        rows = [r[clock] for r in d["outputs"]]
        assert [r["seed"] for r in d["outputs"]] == [17, 29, 43]
        observed = d["readout"][clock]
        stats = {}
        for arm in rows[0]["scores"]:
            values = np.array([r["scores"][arm] for r in rows])
            assert values.shape == (3, 96, 2) and np.isfinite(values).all()
            stats[arm] = values.reshape(3, 32, 3, 2).mean((0, 2, 3))
        np.testing.assert_allclose(stats["alternative_sibling"], (stats["alternative_1"] + stats["alternative_2"]) / 2, atol=1e-7)
        out = {}
        for arm, ratio in gates.items():
            check = observed["gates"][arm]
            result = interval(stats["A6_two"] - ratio * stats[arm])
            np.testing.assert_allclose(result, [check[k] for k in ("diff", "lo", "hi")], atol=1e-10)
            assert bool(result[2] <= 0 if clock == "earlier" else result[2] < 0) == check["passed"]
            out[arm] = result
        for arm in ("A0", "A-empty", "imitation", "full", "FIFO", "reservoir", "max_distance"):
            check = observed["contrasts"][arm]
            np.testing.assert_allclose(interval(stats["A6_two"] - stats[arm]),
                                       [check[k] for k in ("diff", "lo", "hi")], atol=1e-10)
        paths = np.array([[r["paths"][k] for k in ("A6_two", "imitation")] for r in rows])
        assert paths.shape == (3, 2, 96, 2)
        same = np.all(np.sort(paths[:, 0], -1) == np.sort(paths[:, 1], -1), -1)
        overlap = (paths[:, 0, :, :, None] == paths[:, 1, :, None, :]).any(-1).sum(-1)
        audit[clock] = dict(verified_gates=out, percent_change_vs_recent=float(100*(stats["A6_two"].mean()/stats["A0"].mean()-1)),
                            same_retained_pair=int(same.sum()), overlap_counts=np.bincount(overlap.ravel(), minlength=3).tolist(),
                            vs_imitation_by_seed=observed["contrasts"]["imitation"]["seed_diff"],
                            calls={k: sum(r[k] for r in rows) for k in ("recent_calls", "adapter_calls", "reservoir_pairs", "table_recent_calls")})
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
