"""Compare every observed-cost DP arm to the trained A6 controls after adding sampled gradients."""
import json
import numpy as np

import check_acquisition_sampled as S
from acquisition_start_interaction import summarize

H = S.H
DISPLAY = {"terminal": "final", "mixed": "mixed", "cold": "random"}


def pretty(key):
    if key in H.PAFU:
        return "PaFu-KV "+("write-once" if key.endswith("write") else "rescoring")
    start, *rest = key.split("_")
    if rest == ["B0"]:
        return DISPLAY[start].capitalize()+" supervision"
    goal, method = rest
    name = {"CE": "Continued supervision", "DP": "Exact DP",
            "sampled": "Sampled gradient", "imitate": "Imitation"}[method]
    initial = "random start" if start == "cold" else DISPLAY[start]+" supervision"
    return f"{name} · {initial} · {DISPLAY[goal]} feedback"


def panel(v, original, weights):
    sets = []
    for i, m in enumerate(H.SEEDS):
        records = H.learned_fit(v, m, "all", original["fits"][i])
        results = {name: vec[2] for name, vec in records.items()}
        for start, (ref, row) in S.check_seed(v, m).items():
            H.close(results[start+"_mixed_DP"], ref["mixed"], "changed DP comparison")
            results[start+"_mixed_sampled"] = np.asarray(row["mixed"])
        sets.append(results)
    policies = sorted(k for k in sets[0] if k.endswith("_DP"))
    controls = sorted(k for k in sets[0] if k not in policies)
    if len(policies) != 6 or len(controls) != 16:
        raise ValueError("Incomplete extended panel")
    scores = {k: np.stack([r[k] for r in sets]) for k in policies+controls}
    means = {k: float(x.mean()) for k, x in scores.items()}
    rows = {}
    for p in policies:
        values = {k: summarize(scores[p]-scores[k], weights) for k in controls}
        for k in original["controls"]:
            H.compare(scores[p], scores[k], original["contrasts"]["mixed"][p][k], weights, (v,p,k))
        rows[p] = dict(contrasts=values, wins=[k for k, r in values.items() if r["hi"] < 0],
                       losses=[k for k, r in values.items() if r["lo"] > 0],
                       lowest_mean=means[p] < min(means[k] for k in controls))
    return dict(means=means, controls=controls, policies=rows)


def report():
    S.main()
    raw = H.read(H.LEARNED/"summary.json")["data"]
    weights = H.bootstrap(65433)
    lines = ["# All trained A6 controls including sampled policy gradients", "",
             "This exploratory comparison extends the [original 14-control table](../acquisition_learned_20261213/results.md) "
             "with two [sampled-gradient fits](results.md). The original decision rules remain fixed. "
             "There are 16 control configurations, including multiple starts and schedules of the same methods.", "",
             "Greedy mixed MSE averages the mean earlier forecast and the final forecast equally. "
             "Both use +6 and +12 feature error. Each arm uses two retained and four recent frames. "
             "PaFu-KV differs in causal inputs, architecture and training compute. Imitation uses full-prefix "
             "forecasts as labels. Supervised starts have prior observed-future information. "
             "All rows reuse 32 development families. See [all paired contrasts](extended.json).", ""]
    results = {}
    for v, label in (("v5c", "Distractors"), ("v5b", "Clean")):
        tab = results[v] = panel(v, raw[v], weights)
        means = tab["means"]
        lines.extend(["## "+label, "", "| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved |",
                      "|---|---:|---:|---:|---:|"])
        for name, val in sorted(tab["policies"].items(), key=lambda kv: means[kv[0]]):
            lower, higher = len(val["wins"]), len(val["losses"])
            lines.append(f"| {pretty(name)} | {means[name]:.6f} | {lower} | {higher} | {16-lower-higher} |")
        lines += ["", "The prespecified reference uses final supervision followed by mixed, observed-future DP. "
                  "Negative differences favor the reference.", "",
                  "| Control | Mixed MSE | Reference − control [95%] |", "|---|---:|---:|"]
        for k in sorted(tab["controls"], key=means.get):
            contrast = tab["policies"][H.FOCUS]["contrasts"][k]
            lines.append(f"| {pretty(k)} | {means[k]:.6f} | {H.interval(contrast)} |")
        lines.append("")
    lines += ["Each lower or higher count requires the paired 95% interval to exclude zero. The 20,000 draws "
              "resample 32 independent families with siblings and fitted seeds together. Intervals are conditional "
              "on the three fits and unadjusted for searching across policies. Sorting by mean error does not "
              "establish a winning method. This table does not measure physical actions or independent replication.", ""]
    result = dict(bootstrap=65433, draws=20000, seed_pairs=H.GRID[:3], by_rendering=results,
                  original_sha=H.digest(H.LEARNED/"summary.json"), sampled_sha=H.digest(S.ROOT/"summary.json"))
    (S.ROOT/"extended.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (S.ROOT/"extended.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
