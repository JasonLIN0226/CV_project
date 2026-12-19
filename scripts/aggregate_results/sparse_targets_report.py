"""Create auditable score, cost and forecast attribution tables after paired replay."""
import json
from pathlib import Path
from statistics import mean
import sys

from scripts.aggregate_results import acquisition_sparse as G

OUT = G.ROOT/"runs/sparse_targets_20261214"
LABELS = {"mixed16":"Supervised · 16", "cold16":"Random · 16", "warm4":"Supervised · 4", "cold4":"Random · 4"}
NAMES = ["observed","imitation"]


def fmt(d,percent=False):
    if d is None:
        return "—"
    v,l,h = d["mean"],*d["ci"]
    if percent:
        return f"{100*v:.1f} [{100*l:.1f}, {100*h:.1f}]"
    return f"{v:+.5f} [{l:+.5f}, {h:+.5f}]"


def render(arms):
    records = {}
    for k in arms:
        path = OUT/f"{k}_results.json"
        m = G.read(path)
        z = G.read(OUT/f"{k}_slots.json")
        assert z["scores"]==G.sha(path)
        for obj,src,plan in [(m,"sparse_targets.py","diagnostic.md"),(z,"sparse_targets_slots.py","slots.md")]:
            assert obj["source"]==G.sha(Path(__file__).with_name(src))
            assert obj["plan"]==G.sha(OUT/plan)
        assert [row["seed"] for row in m["rows"]]==list(G.SEEDS)
        for row in m["rows"]:
            for key in NAMES:
                u = row["audit"][key]
                src = OUT if key=="imitation" else G.OUT/"v5c"
                name = k+"_"+str(row["seed"])
                fit = G.read(src/(name+".json"))["fit"]
                assert fit["checkpoint"]==u["selector"] and u["counts"]==fit["train"]["counts"]
                assert all(G.sha(G.ROOT/p)==h for p,h in fit["signature"]["source"].items())
                if key=="imitation":
                    assert G.sha(OUT/(name+".pt"))==u["selector"]
        records[k] = m,z
    lines = ["# Paired PushT forecasts and compute", "",
        "[Plan](protocol.md) · [Forecast identity](diagnostic.md) · [Crossed slots](slots.md) · [Reproduction](reproduction.md)", "",
        "O trains on observed features. I trains on full-prefix forecasts. Both use the same sampled policy-gradient algorithm. Lower MSE is better. Positive O − I favors imitation. Four paths use CPU and 16 paths use H200. Compare targets within each row. The primary test uses 16 paths from the supervised start at +192.", "",
        "| Start · paths | Additional steps | Score | O | I | O − I [95%] |",
        "|---|---:|---|---:|---:|---:|"]
    for k,(m,_) in records.items():
        for delay,score in [("192","loss"),("64","loss"),("0","loss"),("0","mixed")]:
            t = m["summary"][delay][score]
            label = "Mixed" if score=="mixed" else "Final"
            lines.append(f'| {LABELS[k]} | {delay} | {label} | {t["observed"]["mean"]:.5f} | {t["imitation"]["mean"]:.5f} | {fmt(t["gap"])} |')
    lines += ["","## What survives the 192 changing images?", "",
        "Marker labels are used here only for diagnosis. Both hit means both retain at least one frame of the three-frame display. A pair match requires identical frame indices in both slots. All quantities are percentages. The last column is a difference in percentage points.", "",
        "| Start · paths | O hit | I hit | Both hit | Both miss | Same pair | O hit − I hit [95%] |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k,(m,z) in records.items():
        s = m["summary"]["192"]
        vals = [s["hit"][n] for n in NAMES]+[z["plain"][n] for n in ("both","neither")]+[s["same_pair"]]
        lines.append("| "+LABELS[k]+" | "+" | ".join(f"{v['mean']*100:.1f}" for v in vals)+" | "+fmt(s["hit"]["gap"],True)+" |")
    lines += ["","## Why can the objectives rank pairs differently?", "",
        "Let F be the full-prefix forecast and Y the actual future. O and I here denote the two deployed forecasts. The observed gap equals the difference in squared distances to F plus twice the mean of (O − I)(F − Y). The identity was checked for every episode and horizon. Reversal means that the two criteria favor opposite pairs. The percentage in the final column excludes ties within 0.000001 on either criterion. The denominator counts seed and episode combinations. One realized future per history cannot establish that F differs from a conditional mean.", "",
        "| Start · paths | Distance gap to F [95%] | Residual term [95%] | Reversal % of all | Strict comparisons | Reversal % among strict [95%] |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,(m,z) in records.items():
        s = m["summary"]["192"]
        t = z["conditional"]["ranking"]
        lines.append(f'| {LABELS[k]} | {fmt(s["fit"])} | {fmt(s["correction"])} | {100*z["plain"]["flip"]["mean"]:.1f} | {t["count"] if t else 0} | {fmt(t,True)} |')
    lines += ["","| Start · paths | Full-prefix MSE at +192 | O minus full [95%] | I minus full [95%] |",
              "|---|---:|---:|---:|"]
    for k,(m,z) in records.items():
        lines.append(f'| {LABELS[k]} | {m["summary"]["192"]["full"]["mean"]:.5f} | {fmt(z["plain"]["o_full"])} | {fmt(z["plain"]["i_full"])} |')
    lines += ["","## Cross the two slots", "",
        "Keep cases where each policy stores one marked frame and one other frame. Use all four combinations in the same world model, with chronological sorting and the correct actions and ages. The two MSE contributions split the interaction evenly and sum to the gap on this subset. Switching one record requires retrospective access. These are conditional diagnostics.", "",
        "| Start · paths | Eligible / 288 | Same marker % [95%] | Same other frame % [95%] | Marker contribution [95%] | Other contribution [95%] |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,(_,z) in records.items():
        c = z["conditional"]
        lines.append("| "+LABELS[k]+f' | {z["forecasts"]//4} | '+" | ".join(fmt(c[t],t.startswith("common")) for t in ["common_marker","common_other","display","companion"])+" |")
    lines += ["","## Training work per fit", "",
        "Each fitted selector uses 1,350 updates. Visits and the number of recent-context forecasts match exactly. Identical memories within a minibatch share one forecast. The adapter counts below reflect the resulting number of memory-dependent evaluations. Timing covers optimization only. I additionally caches 138,393 full-prefix forecasts and checks 36 two-slot forecasts per fit. Full-prefix setup seconds include these checks. O uses the archived observed projections. Time excludes shared preprocessing, world model training, warm starts, evaluation and job setup. The runs were separate. CPU contention can differ.", "",
        "| Start · paths | Seed pair | Visits | O / I adapter rows | O / I fit seconds | Full setup seconds | O / I final MSE at +192 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for k,(m,z) in records.items():
        for row in m["rows"]:
            u,v = (row["audit"][n] for n in NAMES)
            assert v["reference"]["extra_pairs"]==36 and v["reference"]["full_calls"]==138393
            assert u["counts"]["base_calls"]==v["counts"]["base_calls"]==4151790
            a,b = u["counts"],v["counts"]
            e,g = (mean(row["conditions"]["192"][n]["loss"]) for n in NAMES)
            seed = row["seed"]
            lines.append(f'| {LABELS[k]} | {seed}, {G.SEEDS[seed]} | {a["sampled_queries"]:,} | {a["reader_calls"]:,} / {b["reader_calls"]:,} | {u["seconds"]:.1f} / {v["seconds"]:.1f} | {v["reference"]["seconds"]:.1f} | {e:.5f} / {g:.5f} |')
    lines += ["","The recent-context model processes 4,151,790 rows per fit. A full reusable two-slot loss table would have 60,455,316 pair rows. Each target is compared on the same 32 families of three siblings, using three fixed fitted seed pairs. Bootstrap intervals use 20,000 family draws with seed 65433, preserving all pairings. Ratios recompute both counts for each draw. No multiplicity correction. The 288 seed and episode combinations share 32 independent families.", "",
        "## Input and replay evidence",""]
    for k,(m,z) in records.items():
        highest = max(max(r["audit"][n]["max_abs_error"].values()) for r in m["rows"] for n in NAMES)
        links = " · ".join(f"[fit {seed}]({k}_{seed}.json)" for seed in G.SEEDS)
        lines.append(f"- {LABELS[k]} · [replay]({k}_results.json) · [slot checks]({k}_slots.json) · {links}. Largest native forecast MSE discrepancy {highest:.2g}.")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    arms = sys.argv[1:]
    assert arms and all(k in LABELS for k in arms) and len(set(arms))==len(arms)
    report = render(arms)
    dest = OUT/("scores.md" if set(arms)==set(LABELS) else "cpu.md")
    with dest.open("x") as handle:
        handle.write(report)
