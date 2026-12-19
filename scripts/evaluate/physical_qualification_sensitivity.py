import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q


def values(table):
    n = len(table)
    assert table.shape[1:4] == (3, 2, 16)
    state = table.max(3).mean((1, 2))
    shared = table.mean((1, 2)).max(1)
    cog = table.mean(2).max(2).mean(1)
    def boot(x):
        return q.bootstrap(x.reshape(n//6, -1))
    return dict(state=boot(state), common=boot(shared), cog_improvement=boot(cog-shared),
                inertia_given_cog=boot(state-cog), total=boot(state-shared))


def main():
    args = q.arguments()
    families = json.loads((args.out/"multi_families.json").read_text())
    config = json.loads((args.out/"sensitivity_plan.json").read_text())
    rows = [dict(np.load(args.work/"multi"/str(s)/f"query-{i}.npz")) for s in families["dev"]["seeds"] for i in range(6)]
    errors = np.stack([d["errors"] for d in rows]).reshape(-1, 3, 2, 16, 5)
    assert np.isfinite(errors).all()
    assert not any(d["branches"][..., -1].any() for d in rows)
    out = {"job_id": os.environ["SLURM_JOB_ID"], "plan_sha256": q.sha(args.out/"sensitivity_plan.json")}
    for setting, x in (("all", errors), ("nonzero", errors[..., [0, 1, 3, 4]])):
        out[setting] = {str(t): values((x <= t).astype(float)) for t in config["degrees"]}
        out[setting]["utility_minus_absolute_error_deg"] = values(-x)
    prior = json.loads((args.out/"marginal_values.json").read_text())
    assert np.allclose(prior["multi"]["inertia_given_cog"], out["all"]["8"]["inertia_given_cog"])
    q.dump(args.out/"sensitivity.json", out)
    print(out)


if __name__ == "__main__":
    main()
