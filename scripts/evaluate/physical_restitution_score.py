"""Matched factual controls and a separate, tie-aware restitution value audit."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_restitution as sim
import physical_friction_score as fit
import physical_friction_diagnostic as check

q = sim.q


def renamed(x):
    if isinstance(x, dict):
        return {k.replace("friction", "restitution"): renamed(v) for k, v in x.items()}
    return x


def audit(rows, info, plan):
    assert len(rows) == 192
    for i, row in enumerate(rows):
        assert row["factual"] == i % 6 and float(row["maxerr"]) < 1e-6
        outcomes = row["branches"]
        assert outcomes.shape == (2, 6, 16, 7) and np.isfinite(outcomes).all()
        assert row["paths"].shape == (2, 16, 32, 2) and np.isin(outcomes[..., 6], (0., 1.)).all()
        errors, success = q.score_turn(outcomes[..., 3], outcomes[..., 6] != 0, plan)
        np.testing.assert_array_equal(row["errors"], errors)
        np.testing.assert_array_equal(row["success"], success)
    raw = np.stack([r["branches"][..., 3] for r in rows])
    scores = np.stack([r["success"] for r in rows])
    draws = np.random.default_rng(12012).integers(0, 32, size=(20000, 32))
    results = {}
    for i, name in enumerate(sim.MENUS):
        vals, counts = check.audit(scores[:, i].reshape(32, 6, 3, 2, 16, 5), raw[:, i].reshape(32, 6, 3, 2, 16))
        ci = {k: check.bootstrap(v, draws) for k, v in vals.items()}
        np.testing.assert_allclose(ci["value"], info["menus"][name]["restitution_given_cog"], atol=1.e-14, rtol=0.)
        results[name] = dict(counts=counts, intervals=renamed(ci))
    return results


def main():
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    args = q.arguments()
    assert not args.smoke
    directory, path = sim.config(args)
    dest = path.with_suffix(".score.json")
    if dest.exists():
        raise FileExistsError(dest)
    info = json.loads(path.read_text())
    plan = args.out.parent / "physical_qualification_20261212/plan.json"
    for p in (Path(sim.__file__), Path(q.__file__), Path(sim.screen.__file__), args.out / "protocol.md", plan):
        assert q.sha(p) == info["files"][p.name]
    assert info["states"] == [list(s) for s in sim.STATES]
    assert info["history_manifest"] == q.sha(path.with_suffix(".families.json"))
    train, dev = (info[k]["seeds"] for k in ("train", "dev"))
    assert len(set(train)) == len(train) == 128 and len(set(dev)) == len(dev) == 32 and not set(train) & set(dev)
    assert info["train"]["scenarios"] == 768 and info["dev"]["scenarios"] == 1152
    sha = hashlib.sha256()
    for seed in train + dev:
        for i in range(6):
            sha.update(bytes.fromhex(q.sha(directory / str(seed) / f"result-{i}.npz")))
    rows = list(sim.load_rows(directory, train + dev))
    n = len(train) * 6
    for i, row in enumerate(rows[:n]):
        mask = np.isfinite(row["branches"]).all(axis=(0, 2, 3))
        np.testing.assert_array_equal(mask, np.arange(6) == i % 6)
    extra = audit(rows[n:], info, json.loads(plan.read_text()))
    report = renamed(fit.evaluate(args, rows, n, directory, info))
    for j, name in enumerate(sim.MENUS):
        panel = report["menus"][name]
        ceiling = fit.factual(rows[n:], "success")[:, j].max(1).reshape(32, 6, 5)
        np.testing.assert_allclose(q.bootstrap(ceiling), info["menus"][name]["factual_ceiling"])
        panel["audit"] = extra[name]
        panel["ceiling"] = q.bootstrap(ceiling)
        panel["decision"] = ("stop_F1" if not panel["f1"] else
                             "stop_E3_ceiling" if panel["e3_impossible"] else "complete_E3_controls")
        print(name, panel["decision"], panel["ceiling_minus_best"], panel["paired"]["full-recent"])
    sources = (Path(__file__), Path(fit.__file__), Path(fit.fit.__file__), Path(check.__file__), path)
    report.update(job=os.environ["SLURM_JOB_ID"], files={p.name: q.sha(p) for p in sources},
                  ordered_outcomes_sha256=sha.hexdigest(), bootstrap=dict(seed=12012, draws=20000))
    q.dump(dest, report)


if __name__ == "__main__":
    main()
