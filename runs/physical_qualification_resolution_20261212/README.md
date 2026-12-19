# PushT payload resolution check

**The moving payload still fails the mechanical gate.** All three models agreed across the two finest timesteps within the specified tolerances. Only the rigid assembly passed every physical check. The [Torch report](resolution_26418206.json) records nine isolated impulse tests and 36 native push simulations. Both comparisons involving a moving payload remain disqualified.

| Side pushes | 1 ms | 0.5 ms | Limit |
|---|---:|---:|---:|
| Weak rail, peak transverse error | 1.175 px | 1.172 px | ≤ 1 px |
| Finite lock, peak travel | 22.261 px | 22.269 px | ≤ 0.5 px |
| Rigid body, peak travel | < 0.001 px | < 0.001 px | ≤ 0.5 px |

At 0.5 ms, the finite lock still moved by 22.27 px in the shell frame while the integrated tangential velocity was effectively zero. On the weak rail the two measurements agreed to within 0.001 px, but the mass strayed too far off the rail. Finer steps alone do not repair either failure.

The [previous development pilot](../physical_qualification_slider_20261212/README.md) measured 22.39 px of nominally locked travel despite essentially zero tangential speed after each solve. This [prespecified check](plan.json) asks whether the apparent slide survives timestep refinement and whether a rigid assembly behaves consistently under identical commands.

## Locked limit

The rigid reference attaches a point mass $m_p=0.4$ at $y_p=15$ to the shell of mass $m_s=0.6$, center $y_s$ and centroidal inertia $I_s$. Both centers have local $x=0$. One rigid body has

$$
y_c=\frac{m_s y_s+m_p y_p}{m_s+m_p},\qquad
I_c=I_s+m_s(y_s-y_c)^2+m_p(y_p-y_c)^2.
$$

The slider's freely spinning mass receives impulses at its center, so there is no extra spin inertia in this translational lock. The reference fixes the rail coordinate by construction. Its independent checks reconstruct momentum, angular momentum and energy from material-point velocities in the isolated impulse tests. External contact and damping preclude conservation of the assembly alone during pushes.

## What counts as a pass

For the weak slider, original finite-force lock and rigid reference, run the same left, right and centered top pushes. Keep the 10 Hz commands and 100 Hz controller. Split each 10 ms physics call into 1, 5, 10 or 20 equal steps. Apply the original capped tangential impulse after each slider solve. No positions are reset during a trajectory.

All original limits apply at both finest resolutions. At all 48 observation times compare 1 ms with 0.5 ms. The maximum discrepancies must stay within 0.5 px along the rail, 1 px at the shell origin and 0.5° in heading. Compare reset pixels and commands across conditions and every frame against a separate rendering of the visible geometry alone.

The native environment sets Pymunk damping to zero, which removes prior velocity at each damping update. Refinement therefore changes how often velocity is removed. Agreement checks numerical stability over this specific range only. A passing rigid reference cannot validate the finite-force lock. Neither comparison establishes a useful memory task or authorizes advancing to task evaluation.

The [Torch job](../../torch/physical_qualification_resolution.sbatch) runs the [diagnostic](../../scripts/evaluate/physical_qualification_resolution.py). Each job writes a unique report and separates public observations from internal trajectories in scratch.
