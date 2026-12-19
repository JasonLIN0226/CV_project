"""Joint paired comparisons for observed-future and full-forecast retention."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs/acquisition_adapter_cross_20261213"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(version):
    files = [ROOT/f"{version}-{s}.json" for s in (17,29,43)]
    data = [json.loads(p.read_text()) for p in files]
    assert [d["selector_seed"] for d in data] == [113, 127, 149]
    assert [d["seed"] for d in data] == [17, 29, 43]
    groups = np.array(data[0]["groups"])
    idx = np.stack([np.flatnonzero(groups == g) for g in sorted(set(groups))])
    assert idx.shape == (32, 3)
    for d in data:
        assert np.array_equal(groups, d["groups"]) and d["variant"] == version
        assert d["source"] == digest(ROOT.parents[1]/"scripts/train_scorer/acquisition_adapter_cross.py")
        assert d["plan"] == digest(ROOT/"protocol.md")
        assert all(v["updates"] == 450 for v in d["training"].values())
    draws = np.random.default_rng(6121729).integers(0, 32, (20000, 32))
    def interval(z):
        assert z.shape == (3, 32, 3, 2) and np.isfinite(z).all()
        x = z.mean((0, 2, 3))
        return dict(mean=float(x.mean()), ci=np.quantile(x[draws].mean(1), [.025, .975]).tolist(),
                    seed=z.mean((1, 2, 3)).tolist())
    out = dict(files={p.name:digest(p) for p in files})
    for clock in ("terminal", "control"):
        drift = max(v for d in data for v in d[clock]["repeat_max_abs"].values())
        x = {k: np.stack([np.array(d[clock]["errors"][k])[idx] for d in data]) for k in data[0][clock]["errors"]}
        diffs = {row + " common model": interval(x[row + "_obs"] - x[row + "_imit"])
                 for row in ("orig", "fixed", "obs", "imit")}
        diffs["Each adapted to its own selector"] = interval(x["obs_obs"]-x["imit_imit"])
        diffs["Difference in adaptation gains"] = interval((x["obs_obs"]-x["orig_obs"])-(x["imit_imit"]-x["orig_imit"]))
        diffs["Observed deployment, own minus other training"] = interval(x["obs_obs"] - x["imit_obs"])
        diffs["Imitation deployment, own minus other training"] = interval(x["imit_imit"] - x["obs_imit"])
        diffs["Average matched minus crossed training"] = interval(
            (x["obs_obs"] - x["imit_obs"] + x["imit_imit"] - x["obs_imit"]) / 2)
        for name, label in (("obs","Observed"), ("imit","Imitation")):
            for k, tag in ((name+"_empty","masked"), (name+"_"+name+"_swap","sibling swap"),
                           ("fixed_"+name,"fixed training"), ("orig_"+name,"original"),
                           ("zero_empty","updated A6 empty"), ("empty_empty","updated A-empty")):
                diffs[label+" minus "+tag] = interval(x[name+"_"+name]-x[k])
        gate = interval(x["obs_obs"] - (1. if clock == "terminal" else 1.05)*x["imit_imit"])
        out[clock] = dict(means={k:interval(v) for k,v in x.items()}, differences=diffs, gate=gate, max_drift=drift)
    out["passed"] = all(out[c]["gate"]["ci"][1] < 0 for c in ("terminal","control"))
    return out


def render(v, report):
    clocks = ("terminal","control")
    text = [f"## {v}", "", "| Adapter training | Observed final | Imitation final | Observed earlier | Imitation earlier |",
            "|---|---:|---:|---:|---:|"]
    for name, key in (("Unchanged", "orig"), ("Fixed histories","fixed"), ("Observed policy","obs"), ("Imitation policy","imit")):
        text.append("| " + name + " | " + " | ".join(f"{report[c]['means'][key+'_'+s]['mean']:.5f}"
                                                   for c in clocks for s in ("obs", "imit"))+" |")
    text.extend(["", "| Difference in MSE | Final [95%] | Earlier [95%] |", "|---|---:|---:|"])
    def show(r):
        return f"{r['mean']:+.5f} [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]"
    for k in report["terminal"]["differences"]:
        text.append("| " + k + " | " + " | ".join(show(report[c]["differences"][k]) for c in clocks)+" |")
    text.extend(["", "The joint criterion for a benefit of observed-future supervision " +
                 ("passed." if report["passed"] else "was not met.") +
                 f" Maximum absolute drift from the earlier adapter run was {max(report[c]['max_drift'] for c in clocks):.3g}.", ""])
    return text


if __name__ == "__main__":
    report = {v:summarize(v) for v in ("v5c","v5b")}
    lines = ["# Which selector benefits from adapting the world model?", "",
             "[Design](protocol.md) · [Paired estimates, intervals and seed effects](paired.json)", "",
             "Each row holds the world model fixed and changes the deployed selector. The first four differences subtract imitation from observed-future selection. The next compares the two systems when each uses its own adapted model. The gain interaction subtracts the imitation change from the observed change, with negative values favoring observed-future selection. The earlier clock precedes the final query by 20 frames.", "",
             "These are development observations conditional on three paired fits. Intervals resample 32 physical families, keeping siblings and fitted seeds together. Both arms receive the same new adapter training against real futures. The original selector targets differ. The experiment measures forecast accuracy under recorded actions.", ""]
    for v, content in report.items():
        lines.extend(render(v, content))
    (ROOT/"paired.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (ROOT/"results.md").write_text("\n".join(lines)+"\n")
