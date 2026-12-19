"""Read-only diagnostic of matched friction interventions in development_fresh."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(array, replicates):
    family = array.reshape(32, -1).mean(1)
    low, high = np.quantile(family[replicates].mean(1), [.025, .975])
    return [float(family.mean()), float(low), float(high)]


def audit(success, turn):
    # [family, observed sibling, CoG, friction, candidate, goal]
    best = success.max(-2)
    opt = success == best[..., None, :]
    low, high = success[..., 0, :, :], success[..., 1, :, :]
    changed = low != high
    wins = (low & high).any(-2)
    common = (opt[..., 0, :, :] & opt[..., 1, :, :]).any(-2)
    attainable = best.all(-2)
    impossible = ~best.any(-2)
    only_one = best[..., 0, :] != best[..., 1, :]
    conflict = ~common
    np.testing.assert_array_equal(conflict, attainable & ~wins)
    np.testing.assert_array_equal(common, wins | only_one | impossible)
    clairvoyant = best.mean(-2)
    robust = success.mean(-3).max(-2)
    gain = clairvoyant - robust
    np.testing.assert_array_equal(gain, .5*conflict)
    wrong_score = (opt * success[..., ::-1, :, :]).sum(-2) / opt.sum(-2)
    regret = best[..., ::-1, :].astype(float)-wrong_score
    assert np.all((regret >= 0.) & (regret <= 1.))
    wrong = regret.mean(-2)
    np.testing.assert_array_equal(wrong[conflict], np.ones(conflict.sum()))
    raw = np.abs(turn[..., 1, :]-turn[..., 0, :])
    out = dict(turn_change_deg=raw, changed_action_goal=changed, any_action_changes=changed.any(-2),
               common_optimum=common, common_success=wins, only_one_feasible=only_one,
               neither_feasible=impossible, conflict=conflict, known_friction=clairvoyant,
               best_without_friction=robust, value=gain, assume_low_true_high=regret[..., 0, :],
               assume_high_true_low=regret[..., 1, :], always_wrong=wrong,
               wrong_regret_common_success=wrong*wins, wrong_regret_only_one=wrong*only_one,
               wrong_regret_conflict=wrong*conflict, fixed_assume_low=.5*regret[..., 0, :],
               fixed_assume_high=.5*regret[..., 1, :])
    counts = {k:int(x.sum()) for k, x in out.items() if x.dtype == bool}
    counts.update(paired_queries=int(common.size), paired_actions=int(raw.size),
                  paired_action_goals=int(changed.size), raw_differences_over_180=int((raw > 180).sum()),
                  affected_families=int(conflict.reshape(32,-1).any(1).sum()),
                  changed_with_common_optimum=int((changed.any(-2) & common).sum()))
    return out, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.out/"development_fresh.json"
    receipt = json.loads(source.read_text())
    assert receipt["states"] == [[c, mu] for c in ("left", "center", "right") for mu in (.05, .85)]
    assert receipt["dev"]["scenarios"] == 1152 and receipt["dev"]["maxerr"] == 0
    seeds = receipt["dev"]["seeds"]
    assert len(set(seeds)) == len(seeds) == 32 and not set(seeds) & set(receipt["train"]["seeds"])
    assert sha(Path(__file__).with_name("physical_friction.py")) == receipt["files"]["physical_friction.py"]
    digest = hashlib.sha256()
    branches = []
    for seed in seeds:
        for sibling in range(6):
            path = args.work/"development_fresh"/str(seed)/f"result-{sibling}.npz"
            digest.update(bytes.fromhex(sha(path)))
            with np.load(path, allow_pickle=False) as d:
                assert int(d["factual"]) == sibling and float(d["maxerr"]) == 0.
                b = d["branches"]
                assert b.shape == (2, 6, 16, 7) and np.isfinite(b).all()
                assert d["paths"].shape == (2, 16, 32, 2)
                assert np.isin(b[..., 6], (0., 1.)).all()
                angles = np.abs((b[..., 3, None]-np.array([-30,-15,0,15,30])+180.) % 360.-180.)
                np.testing.assert_array_equal(d["errors"], angles)
                np.testing.assert_array_equal(d["success"], (angles <= 8.) & (b[..., 6, None] == 0.))
                branches.append((d["success"], b[..., 3]))
    ok, turn = map(np.stack, zip(*branches))
    replicates = np.random.default_rng(12012).integers(0, 32, size=(20000, 32))
    report = dict(job=os.environ["SLURM_JOB_ID"], source_job=receipt["job"],
                  source_sha256=sha(source), diagnostic_sha256=sha(Path(__file__)),
                  ordered_result_hashes_sha256=digest.hexdigest(), families=len(seeds),
                  bootstrap=dict(draws=len(replicates), seed=12012, percentiles=[2.5, 97.5]),
                  menus={})
    store = {}
    for i, name in enumerate(("oblique","straight")):
        measures, counts = audit(ok[:, i].reshape(32, 6, 3, 2, 16, 5), turn[:, i].reshape(32, 6, 3, 2, 16))
        intervals = {k:bootstrap(v, replicates) for k, v in measures.items()}
        original = receipt["menus"][name]
        np.testing.assert_allclose(intervals["value"], original["friction_given_cog"], atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(intervals["turn_change_deg"][0], original["friction_turn_change_deg_mean"],
                                   atol=1.e-14, rtol=0.)
        report["menus"][name] = dict(counts=counts, intervals=intervals)
        store[name] = measures
        print(name, counts, intervals["value"], intervals["always_wrong"])
    report["oblique_minus_straight"] = {k:bootstrap(v.astype(float)-store["straight"][k], replicates)
                                        for k, v in store["oblique"].items()}
    dest = args.out/"friction_ties_diagnostic.json"
    with dest.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
