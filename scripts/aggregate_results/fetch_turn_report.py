"""Generate the numeric appendix from paired development records."""
import json
import numpy as np

from scripts.aggregate_results import fetch_turn as T


def read(name):
    return json.loads((T.OUT/f"{name}.json").read_text())


def pct(r):
    return f"{100*r['mean']:.2f}"


def diff(r):
    a,b = r["ci"]
    return f"{100*r['mean']:+.2f} [{100*a:+.2f}, {100*b:+.2f}]"


def main():
    camera = read("camera_scores")
    jitter = read("reseat_scores")
    native = read("scores_30_10")
    x = read("interventions")
    native["swaps"] = x["swaps"]
    settings = dict(Instrument=native,Camera=camera,Reseated=jitter["direct"],Both=jitter["rgb"])
    labels = dict(prior="Prior",recent="Geometry",react="Reactive",empty="No records",first="First two",
                  fifo="Last two",times="First and last",reservoir="Reservoir",face_last="Latest per face",
                  turn="Largest rotations",priority="Command priority per face",turn_face="Largest rotation per face",
                  compact="Additive response",gru="Recurrent",project="Projected pair",full="Full history",
                  advance="Advance request",subset="Privileged shared subset")
    lines = ["# FetchPush · numerical appendix","","[Overview](README.md) · [Controls](controls.md) · [Reproduction](reproduction.md)","",
             "The four columns use the same delivery outcomes. Instrument uses the yaw sensor. Camera replaces it with a measured image angle. Reseated adds placement error to the instrumented setup. Both uses the camera with placement error. Success is a percentage. Differences are points with 95% paired fixture intervals.","",
             "| Controller | Instrument | Camera | Reseated | Both |","|---|---:|---:|---:|---:|"]
    for k,name in labels.items():
        lines.append("| "+name+" | "+" | ".join(pct(z["stats"][k]) for z in settings.values())+" |")
    lines += ["","## Paired differences","","| Setting | Full − recent | Recovery | Pair − strongest simple | Shared subset ceiling − strongest simple | Perfect action − strongest simple |","|---|---:|---:|---:|---:|---:|"]
    for key,z in settings.items():
        m = z["stats"]
        assert z["best"]=="gru" and z["baseline"]=="recent"
        limit = T.ci(np.array(native["stats"]["state"]["families"])-m["gru"]["families"])
        lines.append(f"| {key} | {diff(m['history'])} | {100*z['recovery']:.1f}% | {diff(m['lead'])} | {diff(m['upper_lead'])} | {diff(limit)} |")
    lines += ["","## Scores by seed","","| Setting | Seed | Set model, full | Projected pair | GRU | Pair minus GRU |","|---|---:|---:|---:|---:|---:|"]
    for key,z in settings.items():
        m = z["stats"]
        for seed in T.SEEDS:
            a,b,c = [m[f"{k}_{seed}"] for k in ("full","project","gru")]
            lines.append(f"| {key} | {seed} | {pct(a)} | {pct(b)} | {pct(c)} | {diff(T.ci(np.array(b['families'])-c['families']))} |")
    lines += ["","## Primary sensor at four tolerances","","The no-history baseline uses geometry at the first three tolerances. At the strictest threshold the empty-memory world model wins the no-history comparison.","","| Position, heading | Best without history | Perfect state | Full | Pair | GRU | Full − best without history | Pair − GRU | Shared ceiling − GRU |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mm,deg in T.CASES:
        r = read(f"scores_{mm}_{deg}")
        m = r["stats"]
        assert r["best"]=="gru"
        lines.append(f"| [{mm} mm, {deg}°](scores_{mm}_{deg}.json) | "+" | ".join([pct(m[k]) for k in (r["baseline"],"state","full","project","gru")]+[diff(m[k]) for k in ("history","lead","upper_lead")])+" |")
    lines += ["","## Replace the evidence while holding the delivery fixed","","Compare success using the right calibration to a donor drawn uniformly, including self. The load axes are relative to the requested face. These interventions overlap and do not sum to the joint effect. An actively misleading memory can be worse than having none.","",
              "| Sensor | Control | Lateral position | Longitudinal position | Surface | All |","|---|---|---:|---:|---:|---:|"]
    for key,z in settings.items():
        for k in ("project","gru","compact","full"):
            lines.append(f"| {key} | {labels[k]} | "+" | ".join(diff(z["swaps"][k][p+"_effect"]) for p in ("lateral","longitudinal","surface","all"))+" |")
    lines += ["","## Which part changed with placement?","","See [the diagnostic design](selection.md). Rows are measurement channels. In Sij, i indicates the source of the chosen IDs and j the source of the stored measurements. The value 0 uses the original setup and 1 introduces the placement change.","",
              "| Channel | S00 | S01 | S10 | S11 | Pair changed | Change in pair − GRU |","|---|---:|---:|---:|---:|---:|---:|"]
    selection = read("selection")
    for key in ("direct","rgb"):
        r=selection[key]
        lines.append("| "+key+" | "+" | ".join(pct(r[k]) for k in ("s00","s01","s10","s11","switch"))+" | "+diff(r["gap_change"])+" |")
    lines += ["","| Channel | ID contribution | Content contribution | Interaction | Total |","|---|---:|---:|---:|---:|"]
    for key in ("direct","rgb"):
        r=selection[key]
        lines.append("| "+key+" | "+" | ".join(diff(r[k]) for k in ("ids","content","interaction","total"))+" |")
    lines += ["","The contributions average the two orders of changing the inputs. They sum to the total and each already includes half the interaction. Changing only the selected identities in the perturbed camera condition gives "+diff(selection["rgb"]["ids_last"])+" points.",""]
    (T.OUT/"tables.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
