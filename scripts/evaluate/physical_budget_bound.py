"""No-fit E3 upper bounds for a single station address with frozen recent fallback."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q

STUDY = "physical_budget_20261213"
PROTOCOL = "e1945aa8a1fd5021d2d3fbe4d6b5f837cca8cd11be45c13e7eb1215b07fe0ec8"
ARCHIVE = "28fcf09c6917dc2a9eeb4aed35e183f5b8d7794c6c553b9998ebc733ee44af58"
F1 = "c6d7f5c931d31a40e6f0bf5fe5ad842e625888da52fa1201e757882a28fc08ec"
OPEN = "cf2430378270d1229006f26c9e4eecb1706f478ba68890ecdcf8780bb597c204"
PLAN = "3bbbf8aa00d5124439712d39e04baf61a6e236258e6eea5c89f10d9addadf834"
SEEDS = [17, 29, 43]


def check(ok, label):
    if not ok:
        raise ValueError(f"Invalid {label}")


def checked(path, expected):
    check(q.sha(path) == expected, f"digest of {path}")
    if path.suffix == ".json":
        return json.loads(path.read_text())


def sources(base, out):
    dest = base / "runs" / STUDY
    checked(dest/"bound_protocol.md", PROTOCOL)
    prior = checked(dest/"budget_26503455.json", ARCHIVE)
    checked(dest/"protocol.md", prior["protocol"])
    checked(Path(__file__).with_name("physical_budget.py"), prior["code"])
    earlier = dest.parent/"roadmap_20261212"
    e4 = checked(earlier/"e4_26431896.json", prior["archive"])
    checked(earlier/"physical_e4_protocol.md", e4["protocol"])
    checked(Path(__file__).with_name("physical_roadmap_e4.py"), e4["code"])
    f1 = checked(out/"stations_f1.json", F1)
    old = checked(out/"stations_open.json", OPEN)
    checked(out/"stations_plan.json", f1["plan_sha256"])
    for script, digest in old["source_sha256"].items():
        checked(Path(__file__).with_name(script), digest)
    plan = checked(out/"plan.json", PLAN)
    manifest = checked(out/"multi_families.json", prior["source"])
    seeds = manifest["dev"]["seeds"]
    check(len(seeds) == len(set(seeds)) == 32 and not set(seeds).intersection(manifest["train"]["seeds"])
          and f1["source_sha256"] == e4["source"] == prior["source"], "development pairs")
    check(plan["goals_degrees"] == [-30, -15, 0, 15, 30] and plan["action_steps"] == 32
          and plan["recent_window"] == 4 and plan["tolerance_degrees"] == 8, "action definition")
    check(prior["seeds"] == SEEDS and prior["bootstrap_seed"] == 12012 and prior["draws"] == 20000
          and prior["paired_families"] == 16 and prior["model_calls"] == 1 and prior["output_bytes"] == 640
          and prior["choice_file"] == "budget_choices_26503455.npz", "original screen")
    return prior, plan, seeds


def factual_labels(work, seeds, plan):
    labels = []
    for seed in seeds:
        for i in range(6):
            with np.load(work/"multi"/str(seed)/f"query-{i}.npz", allow_pickle=False) as src:
                x = src["branches"][i]
                check(int(src["factual"]) == i and x.shape == (16, 7) and np.isfinite(x).all()
                      and np.isin(x[:, 6], (0, 1)).all() and float(src["maxerr"]) < 1e-6, "factual branch")
                violation = x[:, 6].astype(bool)
                error, relaxed = q.score_turn(x[:, 3], violation, plan)
                np.testing.assert_array_equal(relaxed, src["success"][i])
                labels.append((error <= 4) & ~violation[:, None])
    return np.stack(labels).astype(np.int64)


def outcomes(ids, labels):
    check(ids.shape == (3, 192, 5) and ids.dtype.kind in "iu" and np.all((0 <= ids) & (ids < 16))
          and labels.shape == (192, 16, 5) and np.isin(labels, (0, 1)).all(), "choices or labels")
    played = labels[np.arange(192)[:, None], ids, np.arange(5)]
    return played.transpose(1, 2, 0).reshape(16, 2, 6, 5, 3)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12, equal_nan=False)


def replay(work, prior, labels):
    choice_file = work/prior["choice_file"]
    checked(choice_file, prior["choices"])
    ceiling = np.broadcast_to(labels.max(1).reshape(16, 2, 6, 5, 1), (16, 2, 6, 5, 3))
    scores = {"ceiling": ceiling}
    with np.load(choice_file, allow_pickle=False) as ids:
        check(set(ids.files) == set(prior["controls"]) | {"full"}, "saved control list")
        with np.load(work/"stations"/"stations_choices.npz", allow_pickle=False) as original:
            for k in ("recent", "full"):
                np.testing.assert_array_equal(ids[k], original[k])
        for name in ids.files:
            scores[name] = outcomes(ids[name], labels)
    recent = scores["recent"]
    for k, x in (("factual_ceiling", ceiling), ("full_minus_recent", scores["full"]-recent),
                 ("full", scores["full"]), ("recent", recent)):
        close(q.bootstrap(x), prior["anchors"][k])
    for k, old in prior["controls"].items():
        x = scores[k]
        close(q.bootstrap(x), old["success"])
        close(q.bootstrap(x-recent), old["gain_over_recent"])
        close(q.bootstrap(ceiling-x), old["ceiling_minus_control"])
        close(x.mean((0, 2, 3, 4)), old["by_station"])
        close(x.mean((0, 1, 2, 3)), old["by_seed"])
    eligible = [k for k, row in prior["controls"].items() if row["peak_bytes"] <= 24]
    check(eligible == prior["budgets"]["24"]["legal"] and
          max(eligible, key=lambda k: scores[k].sum()) == prior["budgets"]["24"]["best"] == "byte_tail",
          "24-byte witness")
    return scores


def counts(ceiling, recent, full, control):
    """Each Cartesian entry counts successes out of two targets times five goals."""
    arrays = (ceiling, recent, full, control)
    check(ceiling.shape[1:] == (2, 6, 5, 3) and all(x.shape == ceiling.shape and
          np.isin(x, (0, 1)).all() and (x <= ceiling).all() for x in arrays), "station success arrays")

    def split(x):
        summed = x.sum(3, dtype=np.int64)
        return summed[:, 0, :, None, :], summed[:, 1, None, :, :]

    ca, cb = split(ceiling)
    ra, rb = split(recent)
    store_a, store_b = ca + rb, ra + cb
    adaptive = np.maximum(store_a, store_b)
    np.testing.assert_array_equal(adaptive, ca + cb - np.minimum(ca-ra, cb-rb))
    check(np.all((ra+rb <= adaptive) & (adaptive <= ca+cb)), "adaptive envelope")
    out = dict(store_A=store_a, store_B=store_b, adaptive=adaptive)
    for k, x in zip(("ceiling", "recent", "full", "byte_tail"), arrays):
        a, b = split(x)
        out[k] = a+b
        np.testing.assert_array_equal(out[k].sum((1, 2)), 6*x.sum((1, 2, 3)))
    for i, x in enumerate((store_a, store_b)):
        direct = ceiling[:, i].sum((1, 2)) + recent[:, 1-i].sum((1, 2))
        np.testing.assert_array_equal(x.sum((1, 2)), 6*direct)
    return out


def gate(bound, recent, full, control):
    """Use integer counts, keeping exact equality eligible for both criteria."""
    margin = 10*int((bound-control).sum()) - 10*bound.size
    recovery = 10*int((bound-recent).sum()) - 7*int((full-recent).sum())
    return dict(margin_excluded=margin < 0, recovery_excluded=recovery < 0,
                excluded=margin < 0 or recovery < 0)


def report(scores, seeds):
    keys = ("ceiling", "recent", "full", "byte_tail")
    c, r, f, s = (scores[k] for k in keys)
    totals = counts(c, r, f, s)
    recent, full, simple = (totals[k] for k in keys[1:])
    pairs = np.asarray(seeds).reshape(-1, 2)
    check(len(pairs) == len(c), "pair count")
    by_station = {name: {k: q.bootstrap(scores[k][:, i]) for k in keys}
                  for i, name in enumerate(("A", "B"))}
    by_family = [dict(stations=pair.tolist(),
                      station_ceiling=c[i].mean((1, 2, 3)).tolist(),
                      station_recent=r[i].mean((1, 2, 3)).tolist(),
                      successes={k: int(x[i].sum()) for k, x in totals.items()})
                 for i, pair in enumerate(pairs)]
    bounds = {}
    for name in ("store_A", "store_B", "adaptive"):
        x = totals[name]
        contrasts = dict(ceiling_minus_bound=totals["ceiling"]-x, bound_minus_recent=x-recent,
                         bound_minus_byte_tail=x-simple, bound_minus_ten_point_threshold=x-simple-1,
                         bound_minus_recovery_threshold=(x-recent)-.7*(full-recent))
        bounds[name] = dict(upper=q.bootstrap(x/10), successes=int(x.sum()),
                            by_seed=(x.mean((0, 1, 2))/10).tolist(),
                            paired={k: q.bootstrap(v/10) for k, v in contrasts.items()},
                            **gate(x, recent, full, simple))
    return dict(by_station=by_station, by_family=by_family, trials_per_family=10*recent[0].size,
                total_trials=10*recent.size, anchors={k: q.bootstrap(scores[k]) for k in keys},
                bounds=bounds)


def main():
    args = q.arguments()
    check(not args.smoke, "smoke flag for archived replay")
    job = os.environ["SLURM_JOB_ID"]
    output = args.base/"runs"/STUDY/f"bound_{job}.json"
    prior, plan, seeds = sources(args.base, args.out)
    labels = factual_labels(args.work, seeds, plan)
    scores = replay(args.work, prior, labels)
    result = report(scores, seeds)
    result.update(job=job, protocol=PROTOCOL, archive=ARCHIVE, code=q.sha(Path(__file__)),
                  original_job=prior["job"], choices=prior["choices"], source=prior["source"],
                  seeds=SEEDS, bootstrap_seed=12012, draws=20000, paired_families=16,
                  scope="One address shared across all requests, archived recent fallback, common live transitions")
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["bounds"], indent=2))


if __name__ == "__main__":
    main()
