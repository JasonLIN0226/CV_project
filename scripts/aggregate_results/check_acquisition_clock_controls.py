"""Directly decode saved sampled selections and re-bootstrap scores by indexing families."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_implementation as I
from scripts.evaluate import acquisition_clock_controls as C

H, OUT = C.H, C.OUT
FOLLOW = H.RUNS/"acquisition_mixed_start_20261213"
SAMPLED = H.RUNS/"acquisition_sampled_20261213"


def verify(version, seed):
    val, _, basis, (base, _, adapter), _, _, hashes = C.load(version, seed)
    controls = H.read(OUT/version/f"controls_{seed}.json")
    H.check(hashes == controls["hashes"], "validation assets")
    rows = H.read(H.BASE/version/f"crossover_{seed}.json")["scores"]
    errors = {}
    for root, starts in ((SAMPLED, ("cold", "terminal")), (FOLLOW, ("mixed",))):
        packet = H.read(root/version/f"sampled_{seed}.json")
        H.check(packet["families"] == H.FAMILIES and packet["development"] == controls["development"],
                "sampled panel")
        for start in starts:
            key = start+"_mixed_sampled"
            row = packet["scores"][key]
            decoded = I.replay(val, basis, (base, adapter), row["kept"])
            H.close(decoded, row["terminal"], key, 5e-5)
            errors[key] = float(np.abs(decoded-row["terminal"]).max())
            rows[key] = row
    rows.update(controls["scores"])
    rows.update(H.read(H.LEARNED/version/f"targets_{seed}.json")["scores"])
    return rows, errors


def verify_contrast(draws, x, record, name):
    H.check(x.shape == (3, 96), "balanced design")
    family = x.reshape(3, 32, 3).mean((0, 2))
    H.close(record["seed_diff"], x.mean(1), name)
    H.close([record["lo"], record["diff"], record["hi"]],
            [np.percentile(family[draws].mean(1), 2.5), family.mean(), np.percentile(family[draws].mean(1), 97.5)], name)


def main():
    sys.addaudithook(C.guard)
    torch.set_num_threads(2)
    draws = np.random.default_rng(65433).integers(0, 32, (20_000, 32))
    report, gradient, sensitivity = (H.read(f) for f in
        (OUT/"summary.json", FOLLOW/"summary.json", OUT/"weights.json"))
    count = 0
    errors = {}
    for version in H.VERSIONS:
        records, errors[version] = zip(*(verify(version, seed) for seed in H.SEEDS))
        def score(k, m):
            return np.array([r[k][m] for r in records])
        table = report["by_rendering"][version]
        for k, stats in table["means"].items():
            for metric, mean in stats.items():
                H.close(score(k, metric).mean(), mean, (version, k, metric))
        for policy, comparisons in table["contrasts"].items():
            for control, metrics in comparisons.items():
                for metric, cell in metrics.items():
                    d = score(policy, metric)-score(control, metric)
                    verify_contrast(draws, d, cell, (version, policy, control, metric))
                    count += 1
        for metric, cell in gradient["by_rendering"][version]["matched"].items():
            d = score("mixed_mixed_DP", metric)-score("mixed_mixed_sampled", metric)
            verify_contrast(draws, d, cell["contrast"], (version, metric))
            count += 1
        weights = sensitivity["by_rendering"][version]
        for a, b in (("terminal", "final"), ("early", "earlier"), ("mixed", "mixed")):
            row = table["contrasts"][H.FOCUS]["A0"][a]
            for key in row:
                H.close(row[key], weights["effects"][b][key], (version, b, key))
        n = np.asarray(H.read(OUT/version/"controls_17.json")["clocks"])-5
        equal = [(score(k, "early")*(n-1)+score(k, "terminal"))/n for k in (H.FOCUS, "A0")]
        verify_contrast(draws, equal[0]-equal[1], weights["effects"]["equal_queries"], version)
        count += 1
    worst = max(x for fits in errors.values() for seed in fits for x in seed.values())
    n = sum(len(s) for fits in errors.values() for s in fits)*96
    data = dict(terminal_scores=n, max_abs_error=worst, errors=errors, paired_intervals=count,
                script=H.digest(Path(__file__)), reports={str(p.relative_to(H.RUNS)):H.digest(p)
                for p in (OUT/"summary.json", OUT/"weights.json", FOLLOW/"summary.json")})
    out = OUT/"verification.json"
    text = json.dumps(data, indent=2, allow_nan=False)+"\n"
    if not out.exists():
        with out.open("x") as handle:
            handle.write(text)
    H.check(text == out.read_text(), "changed audit")
    print("Reproduced", count, "paired intervals and", n, "sampled terminal scores, maximum error", worst)


if __name__ == "__main__":
    main()
