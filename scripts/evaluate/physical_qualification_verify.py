"""Numerical checks of the frozen action choices, plus paired late-target intervals."""
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import physical_qualification_audit as audit
import physical_qualification_score as fit
import physical_qualification_stations as stations


def single_thread_check(args, held, labels):
    baseline = json.loads((args.out/"audit.json").read_text())["multi"]["runtime_replay"]
    divergent = [row for row in baseline if row["modified_argmax"]]
    details = []
    for record in divergent:
        path = args.work / "checkpoints" / record["checkpoint"]
        assert q.sha(path) == record["sha256"]
        reader = joblib.load(path)
        arm, seed = record["arm"], record["seed"]
        assert arm in ("fixed", "streaming", "full", "recent")
        xx = np.stack([fit.features(d["observed"], d["commands"], arm, None) for d in held])
        p = reader.predict(xx).reshape(-1, 16, 5)
        matched = np.load(args.work/"multi"/f"pred_{arm}_{seed}.npz")
        ix = np.argwhere(p.argmax(1) != matched["ids"])
        assert len(ix) == record["modified_argmax"]
        diff = np.abs(p - matched["predictions"])
        deltas = []
        for i, j in ix:
            prev = matched["ids"][i, j]
            alt = p[i, :, j].argmax()
            before, after = matched["predictions"][i, :, j], p[i, :, j]
            deltas.append(dict(case=int(i), goal_index=int(j), original=int(prev), replay=int(alt),
                               gap_original=float(before[prev]-before[alt]), gap_replay=float(after[alt]-after[prev]),
                               original_success=bool(labels[i, prev, j]), replay_success=bool(labels[i, alt, j])))
        def stable(x):
            return (x >= x.max(axis=1, keepdims=True)-1e-12).argmax(axis=1)
        details.append(dict(arm=arm, seed=seed, divergence=deltas,
                            max_abs_change=float(diff.max()), changed_after_tie_tolerance=int(np.sum(stable(p) != stable(matched["predictions"])))))
    return details


def station_summary(args, labels):
    packet = json.loads((args.out/"stations_f1.json").read_text())
    if not packet["pass"]:
        return {"f1_pass": False}
    station = json.loads((args.out/"stations.json").read_text())
    work = args.work / "stations"
    checks = {}
    with np.load(work/"stations_choices.npz") as f:
        choices = dict(f)
    for name, table in (("open_loop", labels), ("feedback", np.load(work/"stations_reactive.npy"))):
        results = stations.values(table, choices)
        for k, x in results.items():
            assert np.allclose(q.bootstrap(x), station[name]["by_arm"][k]["success"])
        scores = {k: x.reshape(16, 12, 5, 3) for k, x in results.items()}
        best = station[name]["strongest_simple"]
        ceiling = labels.max(1).reshape(16, 12, 5) if name == "open_loop" else None
        checks[name] = audit.paired_metrics(scores, best, ceiling)
        checked = checks[name]["paired"]["full-recent"]
        assert np.allclose(checked, station[name]["paired"]["full-recent"])
    return checks


def main():
    args = q.arguments()
    data, _, labels, _, relaxed, _ = stations.data_and_tables(args)
    held = data[stations.TRAIN:]
    report = dict(job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  numerical_check=single_thread_check(args, held, relaxed),
                  intervals=station_summary(args, labels[stations.TRAIN:]))
    q.dump(args.out/"verification.json", report)
    print(report["numerical_check"])


if __name__ == "__main__":
    main()
