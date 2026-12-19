# How large is the gripper signal?

The [resolution check](impact_probes_sensitivity_report.md) found that restoring the gripper's numerical precision recovered most of the gain. For each fixture, puck and test speed, measure the range of gripper x displacements across the three physical profiles at each time. Take the largest range across the 26 times, then summarize over fixtures, pucks and speeds.

| Split | Commands | 5th percentile (mm) | Median (mm) | 95th percentile (mm) | Peak during steps 3–10 |
|---|---:|---:|---:|---:|---:|
| Train | 1,536 | 0.00663 | 0.06484 | 0.14865 | 1,472 |
| Development | 768 | 0.00892 | 0.07345 | 0.14861 | 748 |

Most profile differences are much smaller than a millimeter. This post hoc check uses all archived calibration speeds, including later ones. The three profiles can differ in both friction and mass. The measurement describes variation across profiles in simulation. It does not establish a sensor specification.

```sh
PYTHONPATH=src:. /private/tmp/cvwm-fetch-env/bin/python -B - <<'PY'
import numpy as np
from scripts.aggregate_results import physical_fetch_impact_probes as I

for split in ("train", "dev"):
    bank = I.P.read(split)
    d = I.displacement(bank["cal_history"], bank["cal_traces"])
    spread = np.ptp(d[..., 1], axis=2)*1000.
    t = spread.argmax(-1)+1
    print(split, t.size, np.percentile(spread.max(-1), [5, 50, 95]), ((3 <= t) & (t <= 10)).sum())
PY
```
