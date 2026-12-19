# Why a 4.48° change in turn is worth only 0.087 success points

**Friction changed at least one oblique push in 2,479 of 2,880 decisions. Only five decisions required different optimal pushes.** An agent uncertain about friction can usually choose a push that works under both values. An agent convinced of the wrong value can miss that choice.

| Paired development comparison | Oblique | Straight control |
|---|---:|---:|
| Mean absolute turn change | 4.48° [4.32, 4.74] | 0.98° [0.90, 1.10] |
| Success flips among 46,080 push–goal pairs | 4,850 · 10.53% [10.44, 10.63] | 1,470 · 3.19% [3.07, 3.32] |
| Decisions with a shared optimal push, ties included | 2,875 · 99.826% [99.618, 100] | 2,879 · 99.965% [99.896, 100] |
| Value of knowing friction, percentage points | 0.087 [0, 0.191] | 0.017 [0, 0.052] |

Fix the geometry, center of gravity and goal. Let $u_L(a),u_H(a)$ be binary success for a push at friction 0.05 and 0.85. With equal weights,

$$
\frac{\max_a u_L(a)+\max_a u_H(a)}{2}
-\max_a\frac{u_L(a)+u_H(a)}{2}
=\tfrac12\mathbf{1}\{\arg\max u_L\cap\arg\max u_H=\varnothing\}.
$$

For oblique pushes, 2,475 cases had a shared **successful** action. In 12 only one friction was solvable, and in 388 neither was. When success is impossible every action ties, so these 400 cases also have a common optimum. The five conflicts each cost half a success.

## What if the planner assumes the wrong friction?

Choose uniformly among optimal pushes for the assumed friction and score them under the true friction. The losses below are relative to knowing the true friction, in success percentage points.

| Assumption | Oblique | Straight control |
|---|---:|---:|
| Assume low when high | 31.80 [31.54, 32.03] | 5.17 [4.91, 5.49] |
| Assume high when low | 22.81 [22.37, 23.31] | 0.37 [0.10, 0.71] |
| Equal mix of both mistakes | 27.30 [27.04, 27.55] | 2.77 [2.53, 3.08] |

Cases with a shared successful push account for **26.94 of the 27.30 points** lost on oblique pushes. Uniform tie-breaking gives weight to actions that work only under the assumed friction. The best policy under uncertainty can deliberately choose a shared winner.

Only [existing development branches](development_fresh.json) were used. Each menu includes 32 families × 6 geometries × 3 known centers of gravity × 5 goals, with the original ±8° tolerance and arena constraints. Brackets show paired 95% bootstrap intervals over 32 families, 20,000 draws with seed 12012. [Torch job 26495106](friction_ties_diagnostic.json) reproduced all success labels and both conditional values. [Analysis code](../../scripts/evaluate/physical_friction_diagnostic.py)
