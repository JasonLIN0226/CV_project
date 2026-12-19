"""Paired family readout for A6 adapter-only development updates."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs/acquisition_adaptation_20261213"
ARMS = ("A0", "A-empty", "C0", "fixed", "sampled", "greedy")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(xs, idx):
    x = xs.mean((0, 2, 3))
    return [x.mean(), *np.quantile(x[idx].mean(1), [.025, .975])]


def fmt(x):
    return f"{x[0]:+.5f} [{x[1]:+.5f}, {x[2]:+.5f}]"


def summarize(version):
    files = [ROOT/f"{version}-{seed}.json" for seed in (17, 29, 43)]
    entries = [json.loads(p.read_text()) for p in files]
    groups = np.array(entries[0]["groups"])
    ids = np.stack([np.flatnonzero(groups == name) for name in sorted(set(groups))])
    assert ids.shape == (32, 3)
    assert [(x["seed"], x["selector_seed"]) for x in entries] == [(17, 113), (29, 127), (43, 149)]
    for r in entries:
        assert r["plan"] == digest(ROOT/"protocol.md") and r["variant"] == version
        assert r["source"] == digest(ROOT.parents[1]/"scripts/train_scorer/acquisition_adaptation.py")
        assert np.array_equal(groups, r["groups"])
    draws = np.random.default_rng(6121729).integers(0, 32, (20000, 32))
    out = dict(inputs={p.name: digest(p) for p in files})
    text = [f"## {version}", "", "| Adapter | Final MSE | Earlier MSE | Final loss minus sibling swap | Earlier loss minus sibling swap |",
            "|---|---:|---:|---:|---:|"]
    for clock in ("terminal", "control"):
        values = {k: np.stack([np.array(r[clock]["errors"][k])[ids] for r in entries])
                  for k in entries[0][clock]["errors"]}
        assert all(x.shape == (3, 32, 3, 2) and np.isfinite(x).all() for x in values.values())
        report = dict(means={k: estimate(v, draws) for k, v in values.items()},
                      per_seed={k: v.mean((1, 2, 3)).tolist() for k, v in values.items()})
        diffs = {}
        for k in ARMS[2:]:
            for control in ("A0", "A-empty", "C0", "fixed", k+"_masked", k+"_sibling", k+"_random", k+"_fifo"):
                diffs[k+"-"+control] = estimate(values[k] - values[control], draws)
        report["contrasts"] = diffs
        report["gates"] = {key: estimate(values["greedy"] - multiplier * values[key], draws)
                           for key, multiplier in ({"A0": .95, "A-empty": .95, "fixed": 1.05}
                                                  if clock == "terminal" else {"A0": 1.05, "fixed": 1.}).items()}
        out[clock] = report
    final, earlier = out["terminal"], out["control"]
    for k in ARMS:
        means = [f"{d['means'][k][0]:.5f}" for d in (final, earlier)]
        gaps = [fmt(d["contrasts"][k+"-"+k+"_sibling"]) if k in ARMS[2:] else "—" for d in (final, earlier)]
        text.append("| " + " | ".join([k, *means, *gaps]) + " |")
    text.extend(["", "| Paired loss difference | Final [95%] | Earlier [95%] |", "|---|---:|---:|"])
    for key in ("greedy-C0", "fixed-C0", "greedy-fixed", "sampled-fixed", "greedy-A0", "greedy-A-empty",
                "greedy-greedy_masked", "greedy-greedy_fifo", "greedy-greedy_random"):
        text.append("| " + " | ".join([key, fmt(final["contrasts"][key]), fmt(earlier["contrasts"][key])])+" |")
    out["repair"] = bool(all(x[2] < 0 for key in ("A0","A-empty") for x in [final["gates"][key]])
                         and earlier["gates"]["A0"][2] < 0)
    out["policy_credit"] = bool(out["repair"] and all(r["gates"]["fixed"][2] < 0 for r in (final, earlier)))
    text += ["", f"Earlier preservation with terminal benefit passed: **{out['repair']}**. "
             f"Additional credit for selecting the training histories passed: **{out['policy_credit']}**.", ""]
    return out, text


def main():
    report = {}
    text = ["# Matched adapter updates with a frozen two-slot selector", "",
            "[Protocol](protocol.md) · [Threshold tests and per-seed losses](paired.json)", "",
            "All results reuse the original development split. Each interval resamples 32 families 20,000 times while keeping the three siblings and three seed pairs together. Lower MSE is better. C0 is the unchanged adapter. Fixed uses two FIFO or reservoir slots, sampled follows the stochastic selector and greedy follows its deployment choices. Only the adapter changes. The final query precedes the push. The earlier query is twenty frames before that.", ""]
    for version in ("v5c", "v5b"):
        report[version], rows = summarize(version)
        text.extend(rows)
    (ROOT/"paired.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (ROOT/"results.md").write_text("\n".join(text)+"\n")


if __name__ == "__main__":
    main()
