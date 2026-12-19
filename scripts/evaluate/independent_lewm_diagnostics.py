"""Post hoc checks of native cadence and projected sibling differences. No model calls."""
import json
import os
from pathlib import Path

import numpy as np

from bounded_memory.environments.pusht.corpora import VERSIONS
from scripts.evaluate.independent_lewm import paired, estimate


def exposure(work, version):
    root = Path(os.environ["BM_SCRATCH"])/"pusht"/VERSIONS[version]["corpus"]
    with np.load(work/(version+"_check.npz"), allow_pickle=False) as check:
        history, native = [], []
        for eid, q in zip(check["ids"], check["q"]):
            with np.load(root/"observations"/(eid+".npz"), allow_pickle=False) as f:
                prefix = f["rgb"][:q-10]
            history.append(prefix)
            native.append(prefix[q%5::5])
        result = {}
        for name, source in [("all_pre_context_frames", history), ("query_aligned_stride5", native)]:
            data = []
            for i in range(0, 96, 3):
                frames = np.stack(source[i:i+3])
                count = sum((frames[k] != frames[j]).any() for j in range(3) for k in range(j))
                data.append(count)
            result[name] = {"zero_distinct_pairs": int(np.sum(np.asarray(data)==0)),
                            "all_pairs_distinct": int(np.sum(np.asarray(data)==3)),
                            "per_family_distinct_pairs": [int(x) for x in data]}
        return result


def diagnose(work, out, version):
    results = exposure(work, version)
    with np.load(out/(version+"_outcomes.npz"), allow_pickle=False) as f:
        n = len(f["target"])
        for i, name in enumerate(["ordinary", "first_contact", "later_contact"]):
            keep = np.zeros((n, 3), bool)
            keep[:, i] = True
            results[name] = paired(f["observed"], f["persistence"], f["donor"], keep)
        y = f["target"][:, 1].reshape(32, 3, -1).astype(np.float64)
        yh = f["predictions"][:, 1].reshape(32, 3, -1).astype(np.float64)
        assert np.max(np.abs(yh-yh[:, :1])) < 1e-4
        ybar = y.mean(1, keepdims=True)
        between = ((y-ybar)**2).mean((1, 2))
        risk = ((yh-y)**2).mean((1, 2))
        common = ((yh-ybar)**2).mean((1, 2))
        np.testing.assert_allclose(risk, common+between, rtol=2e-5, atol=2e-7)
        indices = np.random.default_rng(13901).integers(32, size=(20000, 32))
        results["sibling_fraction_of_query_risk"] = estimate(between[indices].mean(1)/risk[indices].mean(1),
                                                              between.mean()/risk.mean())
    return results


def main():
    work = Path(os.environ["BM_SCRATCH"])/"reproduction/independent_lewm_20261212"
    out = Path(os.environ["BM_REPO"])/"runs/independent_lewm_20261212"
    summary = {"job": os.environ["SLURM_JOB_ID"]}
    for version in ("v5b", "v5c"):
        summary[version] = diagnose(work, out, version)
        print(version, summary[version])
    (out/"diagnostics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
