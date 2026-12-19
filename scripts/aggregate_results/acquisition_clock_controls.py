"""Reconcile common-clock A6 development controls with verified H200 selectors."""
import json
from pathlib import Path

import numpy as np

import acquisition_mixed_start as M

E, H = M.E, M.H
OUT = H.RUNS/"acquisition_clock_controls_20261213"
LABELS = {
    "A0": "Recent only", "A-empty": "Trained empty", "masked": "Masked slots",
    "uniform": "Uniform reservoir", "fifo": "FIFO", "first": "First two",
    "spread": "First and latest", "max_distance": "Maximum distance", "full": "Full prefix",
}
POLICIES = [f"{start}_mixed_{method}" for start in ("terminal", "mixed")
            for method in ("DP", "sampled", "imitate")]
METRICS = ("mixed", "early", "terminal")


def record(version, seed):
    path = OUT/version/f"controls_{seed}.json"
    data = H.read(path)
    old = H.source(version, seed)
    ref = H.RUNS/"acquisition_transfer_20261212"/version/f"transfer_{seed}.json"
    hashes = data["hashes"]
    for key, source in (("script", H.RUNS.parent/"scripts/evaluate/acquisition_clock_controls.py"),
                        ("protocol", OUT/"protocol.md"), ("transfer", ref),
                        ("crossover", H.BASE/version/f"crossover_{seed}.json"),
                        ("clocks", H.BASE/version/"validation_clocks.json")):
        H.check(hashes[key] == H.digest(source), key)
    dev = old["development"]
    H.check(hashes["reader.pt"] == old["fit"]["signature"]["origin"]["reader.pt"]
            and hashes["validation.pt"] == dev["input_sha256"]
            and hashes["validation_clocks.pt"] == dev["sha256"]
            and hashes["bases.pt"] == dev["basis_sha256"], "frozen inputs")
    H.check((data["version"], data["seed"], data["families"], data["development"]) ==
            (version, seed, H.FAMILIES, dev), (version, seed, "pairing"))
    H.check((data["first"], data["horizons"], data["queries"], data["pairs"], data["training_updates"],
             data["simulation_steps"], data["device"], data["split"]) ==
            (6, [6, 12], 4572, 1963545, 0, 0, "cpu", "validation"), "validation coverage")
    audit = data["checks"]
    replay = audit["per_horizon_replay"]
    H.check(replay.keys() == {"terminal", "control"} and audit["matched_pair_ids"] == 768
            and 0 <= audit["max_table_error"] <= 5e-5 and all(
                v.keys() == LABELS.keys() and all(0 <= x <= 5e-5 for x in v.values())
                for v in replay.values()), "replay checks")
    prior = H.read(ref)
    H.check(data["clocks"] == prior["terminal"]["clocks"]
            and sum(t-5 for t in data["clocks"]) == 4572, "query counts")
    scores = data["scores"]
    H.check(scores.keys() == LABELS.keys(), "control inventory")
    for k, row in scores.items():
        name = {"uniform": "reservoir", "max_distance": "diversity", "full": "A6"}.get(k, k)
        H.close(row["terminal"], np.mean(prior["terminal"]["mse"][name], axis=1), k, 5e-5)
    learned = H.read(H.LEARNED/version/f"targets_{seed}.json")
    sampled = H.read(M.S.ROOT/version/f"sampled_{seed}.json")
    followup = H.read(M.OUT/version/f"sampled_{seed}.json")
    for packet in (old, learned, sampled, followup):
        H.check(packet["development"] == dev and packet["families"] == H.FAMILIES, "paired scores")
        for key, row in packet["scores"].items():
            if key in POLICIES:
                H.check(key not in scores, "duplicate")
                scores[key] = row
    H.check(scores.keys() == set(LABELS) | set(POLICIES), "incomplete panel")
    result = {}
    for k, row in scores.items():
        values = np.array([row[j] for j in METRICS])
        H.check(values.shape == (3, 96) and np.isfinite(values).all() and (values >= 0).all(), k)
        H.close(values[0], values[1:].mean(0), k, 1e-6 if k in POLICIES else 1e-12)
        result[k] = values
    return result, dict(seed=seed, receipt=H.digest(path), hashes=hashes, checks=audit)


def analyze(version, panel, weights):
    recs, audit = zip(*(record(version, seed) for seed in H.SEEDS))
    scores = {k: np.stack([r[k] for r in recs], axis=1) for k in recs[0]}
    means = {k: dict(zip(METRICS, x.mean((1, 2)))) for k, x in scores.items()}
    for policy in POLICIES:
        H.close(means[policy]["mixed"], panel["means"][policy], policy)
    effects = {}
    for policy in POLICIES+["A-empty", "masked"]:
        row = effects[policy] = {}
        for control in LABELS:
            if control == policy:
                continue
            a, b = scores[policy], scores[control]
            row[control] = {}
            for key, x, y in zip(METRICS, a, b):
                item = E.summarize(x-y, weights)
                H.compare(x, y, item, weights, (version, policy, control, key))
                row[control][key] = item
    for key in METRICS:
        direct = effects[H.FOCUS]["A0"][key]
        parts = [effects[a][b][key] for a, b in
                 (("A-empty", "A0"), ("masked", "A-empty"), (H.FOCUS, "masked"))]
        H.close(np.sum([p["family"] for p in parts], axis=0), direct["family"], "additivity")
    return dict(means=means, contrasts=effects, audit=audit)


def render(payload):
    lines = [
        "# What does history add across the trajectory?",
        "",
        "[Design](protocol.md) · [All contrasts, fits and checks](summary.json) · "
        "[Trained alternatives](../acquisition_mixed_start_20261213/results.md)",
        "",
        "Scores are standardized forecast MSE averaged over +6 and +12. Earlier error weights the "
        "eligible queries before the final one equally within each episode. Mixed error averages "
        "earlier and final error equally. Lower is better. The reference uses final supervision "
        "followed by mixed exact DP. All selectors use two historical slots plus four recent frames.",
        "",
    ]
    for version, title in M.NAMES.items():
        data = payload["by_rendering"][version]
        means, effects = data["means"], data["contrasts"]
        lines += [f"## {title}", "", "| Method | Earlier | Final | Mixed | Reference − row, mixed [95%] |",
                  "|---|---:|---:|---:|---:|"]
        for k, d in means.items():
            interval = H.interval(effects[H.FOCUS][k]["mixed"]) if k in LABELS else ""
            name = LABELS[k] if k in LABELS else E.pretty(k)
            lines.append(f"| {name} | {d['early']:.6f} | {d['terminal']:.6f} | {d['mixed']:.6f} | {interval} |")
        lines += ["", "| Policy minus control | Earlier [95%] | Final [95%] | Mixed [95%] |",
                  "|---|---:|---:|---:|"]
        for p in POLICIES:
            for c in ("A0", "A-empty"):
                cells = " | ".join(H.interval(effects[p][c][k]) for k in ("early", "terminal", "mixed"))
                lines.append(f"| {E.pretty(p)} − {LABELS[c]} | {cells} |")
        lines += ["", "### Accounting for the reference difference", "",
                  "| Difference | Earlier [95%] | Final [95%] | Mixed [95%] |", "|---|---:|---:|---:|"]
        for p, c, name in (("A-empty", "A0", "Trained empty − recent only"),
                           ("masked", "A-empty", "Masked A6 − trained empty"),
                           (H.FOCUS, "masked", "Selected − masked A6"),
                           (H.FOCUS, "A0", "Selected − recent only")):
            cells = " | ".join(H.interval(effects[p][c][k]) for k in ("early", "terminal", "mixed"))
            lines.append(f"| {name} | {cells} |")
        lines += [""]
    lines += [
        "## Interpretation and checks", "",
        "The first three mean differences add to the fourth. The intervals are paired separately. "
        "Only the selected versus masked contrast in that breakdown holds the A6 weights fixed. "
        "Masking all slots may be outside the adapter's training distribution. The breakdown is descriptive.",
        "",
        "FIFO, the first two, first and latest, maximum distance, uniform reservoir and learned selectors "
        "use the same frozen A6 world model. The reservoir score averages each legal pair's loss exactly. "
        "Full prefix receives more history. Recent only omits the adapter. Trained empty has a separately "
        "trained adapter that always received masked slots.",
        "",
        "The 20,000 common resamples use 32 development families, keeping three siblings and three "
        "matched fits together. The intervals condition on those fits and are unadjusted across comparisons. "
        "No new physical families or actions entered this analysis. Each replay covered 4,572 queries, "
        "checked all nine systems against the archived two queries and verified four rules' retained indices.",
        "",
    ]
    return "\n".join(lines)


def main():
    prior = M.OUT/"summary.json"
    panel = H.read(prior)
    rebuilt = M.aggregate()
    H.check(json.loads(json.dumps(rebuilt, allow_nan=False)) == panel, "archived gradient panel")
    weights = H.bootstrap(65433)
    payload = dict(seed_pairs=H.GRID[:3], families=H.FAMILIES, bootstrap=65433, draws=len(weights),
                   protocol=H.digest(OUT/"protocol.md"), panel_sha=H.digest(prior), source=H.digest(Path(__file__)),
                   by_rendering={v: analyze(v, panel["by_rendering"][v], weights) for v in H.VERSIONS})
    texts = {"summary.json": json.dumps(payload, indent=2, allow_nan=False)+"\n", "results.md": render(payload)}
    for name, text in texts.items():
        if (OUT/name).exists():
            H.check((OUT/name).read_text() == text, "changed report "+name)
    for name, text in texts.items():
        if not (OUT/name).exists():
            with (OUT/name).open("x") as f:
                f.write(text)
        print(OUT/name)


if __name__ == "__main__":
    main()
