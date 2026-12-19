"""Exploratory paired contrasts between the two follow-ups to the 24-byte screen."""
import json
import os
from pathlib import Path

import numpy as np

import physical_budget_bound as b


def compare(scores, seedpairs):
    totals = b.counts(scores["ceiling"], scores["recent"], scores["full"], scores["byte_tail"])
    ceilings = {name: totals[name].mean((1, 2, 3))/10 for name in ("store_A", "store_B", "adaptive")}
    family = {k: scores[k].mean((1, 2, 3, 4)) for k in ("six_bit", "selected12", "byte_tail", "full", "ceiling")}
    stats = {}
    for name in ("six_bit", "selected12", "byte_tail", "full"):
        y = family[name]
        stats[name] = {k: b.q.bootstrap(y-u) for k, u in ceilings.items()}
        stats[name]["by_seed"] = (scores[name].mean((0, 1, 2, 3)) -
                                  totals["adaptive"].mean((0, 1, 2))/10).tolist()
        stats[name]["wins_over_bound"] = int((y > ceilings["adaptive"]).sum())
    b.check(len(seedpairs) == 16 and all(u.shape == (16,) for u in (*family.values(), *ceilings.values())),
            "paired unit")
    return dict(contrasts=stats, by_pair=[dict(pair=pair, **{k: float(v[i]) for k, v in
                                          {**family, **ceilings}.items()}) for i, pair in enumerate(seedpairs)])


def main():
    args = b.q.arguments()
    dest = args.base / "runs" / b.STUDY
    prior, plan, seeds = b.sources(args.base, args.out)
    ref = json.loads((dest / "bound_26503979.json").read_text())
    alt = json.loads((dest / "precision_26503778.json").read_text())
    for record, key, study in [(alt, "prior", "precision"), (ref, "archive", "bound")]:
        b.check(record[key] == b.ARCHIVE and record["source"] == prior["source"]
                and record["seeds"] == b.SEEDS and record["paired_families"] == 16, "changed controls")
        b.checked(Path(__file__).with_name(f"physical_budget_{study}.py"), record["code"])
        b.checked(dest/f"{study}_protocol.md", record["protocol"])
    b.check(alt["bytes_per_station"] == 12 and alt["model_calls"] == 1, "unequal comparisons")
    labels = b.factual_labels(args.work, seeds, plan)
    scores = b.replay(args.work, prior, labels)
    original = b.report(scores, seeds)
    for key, val in original.items():
        b.check(ref[key] == val, f"unmatched {key}")
    data = args.work / alt["choice_file"]
    b.checked(data, alt["choices"])
    with np.load(data, allow_pickle=False) as new:
        for name in ("six_bit", "selected12"):
            y = scores[name] = b.outcomes(new[name], labels)
            b.close(b.q.bootstrap(y), alt["controls"][name]["success"])
            b.close(y.mean((0, 1, 2, 3)), alt["controls"][name]["by_seed"])
            b.close(b.q.bootstrap(y-scores["byte_tail"]), alt["new_minus_control"][name]["byte_tail"]["paired"])
    result = compare(scores, [row["stations"] for row in ref["by_family"]])
    b.close(result["contrasts"]["byte_tail"]["adaptive"],
            -np.asarray(ref["bounds"]["adaptive"]["paired"]["bound_minus_byte_tail"])[[0, 2, 1]])
    job = os.environ["SLURM_JOB_ID"]
    result.update(job=job, code=b.q.sha(Path(__file__)), source=prior["source"], bootstrap=12012,
                  draws=20000, protocols=[alt["protocol"], ref["protocol"]], choices=[alt["choices"],ref["choices"]])
    with (dest / f"paired_{job}.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["contrasts"])


if __name__ == "__main__":
    main()
