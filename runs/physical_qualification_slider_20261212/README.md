# Does a hidden payload physically slide inside PushT?

**TL;DR** The isolated mechanics pass. In native PushT, side pushes move the supposedly locked payload by 22.39 px and the weak configuration exceeds the transverse error limit. All 288 public images reproduce exactly from external geometry alone. **The current solver fails the mechanical gate.** It is unsuitable for memory experiments.

**Scope.** This small development check tests the [movable-payload proposal](../physical_qualification_20261212/redesign.md). The [frozen plan](plan.json) specifies six free-body checks and six native PushT replays. No candidate-action search, decision-value estimate, selector, task-success comparison or confirmation split is involved.

## Coupled mechanics

The unmarked T consists of two uniform rectangles, a 120 × 30 crossbar and a 30 × 90 stem. Together they have mass 0.6. Their centroid and rotational inertia follow from area weighting and the parallel-axis theorem. A separate mass of 0.4 travels along a groove inside the crossbar at local height 15, with endpoints at ±35. The simulator handles normal constraint reactions and end stops. The idealized friction latch caps the impulse transmitted along the rail. No marker, direct adjustment of center of gravity or instantaneous mass repositioning occurs during play.

Let \(p\) be the payload position, \(c\) the shell center of mass, \(e\) the rail tangent, \(v_s(p)\) the shell velocity at \(p\), \(v_m\) the slider velocity, and \(I_s\) the shell inertia. At each substep the relative slip and inverse effective mass are

\[
u=e^\top(v_m-v_s(p)),\qquad
k=m^{-1}+M_s^{-1}+\frac{((p-c)\times e)^2}{I_s}.
\]

The actuator-free friction update is

\[
j=\mathrm{clip}(-u/k,-F_{\max}\Delta t,F_{\max}\Delta t),
\qquad J_m=je,\quad J_s=-je.
\]

Both impulses act at the same world point \(p\). Their net impulse and torque about any origin vanish. For that update alone, the change in kinetic energy is \(ju+kj^2/2\le0\). The finite-step constraint solver is an additional numerical operation. The free-body checks therefore audit whole-trajectory momentum and energy as well as the individual friction updates.

## What is measured

The isolated system has no wall, gravity, pusher or damping. Opposite shell impulses and zero input are tested at both force caps for 500 one-millisecond substeps. The native PushT test uses the original 10 Hz controls, 10 ms solver steps and the original dissipative setting. Left, right and centered top pushes use identical commands for weak and locked conditions. The external pusher and simulator damping exchange momentum with the system, so only the internal impulse check carries over to these trajectories.

The public observation files contain RGB and commands. The payload has no renderable shape, and the renderer hides constraint geometry. An independent, payload-free PushT instance renders matching shell and pusher poses for a byte comparison of every public frame. Force limits, slider coordinates, contact information, solver residuals and the filename correspondence remain separate diagnostic data.

[Mechanics code](../../scripts/evaluate/physical_qualification_slider.py) · [One-CPU Torch launcher](../../torch/physical_qualification_slider.sbatch)

## Results

[Torch job 26371033](mechanics_26371033.json) evaluated all twelve cases on one CPU core. Inspection job 26370652 verified the native integration and drawing path before the pilot. Every trial was retained.

The six isolated trials all pass. Side impulses moved the weak payload by 14.11 px in opposite directions. The high-friction payload moved by less than 0.001 px. Neither moved at rest. Maximum absolute residuals in total linear and angular momentum were 1.85 × 10⁻¹³ and 6.83 × 10⁻¹² in simulator units. Direct impulse exchange, nonincreasing energy within tolerance, settling, transverse error and rail extent passed the prespecified checks.

| Native push | Force setting | Final slide, px | Maximum transverse error, px | Final yaw | Failed criterion |
|---|---|---:|---:|---:|---|
| From left | Weak | −35.58 | 1.247 | +16.38° | Transverse error above 1 px |
| From left | Locked | −22.39 | 0.488 | +16.78° | Locked travel above 0.5 px |
| From right | Weak | +35.58 | 1.247 | −16.38° | Transverse error above 1 px |
| From right | Locked | +22.39 | 0.488 | −16.78° | Locked travel above 0.5 px |
| Centered top | Weak | 0.00 | 0.144 | 0.00° | None |
| Centered top | Locked | 0.00 | 0.144 | 0.00° | None |

Every native replay made contact, stayed in bounds, settled and passed the direct impulse and end-stop tolerances. The weak side traces temporarily exceeded the nominal 35 px rail by 0.74 px, within the specified 2 px numerical tolerance. Both kinds of side push yielded similar yaw despite different apparent travel. Because the high-force condition fails to hold, this result cannot establish the value of a real loading change.

**Visibility check.** Both force settings produced identical reset frames and issued commands for each direction. Every one of the 48 frames per case agreed byte-for-byte with a render containing only the matching external geometry. There are no payload shapes or constraint overlays in these public observations. This checks direct rendering leakage while allowing physical motion to reveal loading.

The pilot used 3,000 isolated solver steps and 2,820 native push steps across 282 commands. The output JSON gives checks, source hashes and the job-specific scratch directory. The public input arrays and diagnostic trajectories are under separate subdirectories. Reproduction uses the check stage with a new job ID and never overwrites prior results. The trial parameters and failure criteria were unchanged.
### Why the lock failed

A [post-hoc audit of the stored substeps](position_audit_26371338.json) compared each slider's local displacement with the time integral of the recorded tangential velocity. The audit ran no new simulations. Under the nominal lock, the largest recorded relative speed in either direction was 2.59 × 10⁻¹⁴ px/s and its signed integral was effectively zero. Yet the local coordinate moved 22.39 px. A single substep could change the coordinate by 0.285 px beyond its first-order velocity prediction. In the weak runs the discrepancy was 1.41 px over the entire trajectory. Both centered top controls had zero discrepancy.

The high cap already removes tangential velocity to numerical precision at each recorded solve. Raising it alone cannot correct a position update that bypasses that velocity. The measurements isolate a discrepancy in the coupled position and velocity updates under external contact. They do not distinguish contact bias, integration order and joint error. A consistent position-level latch and contact solve must pass these same locked, sliding, momentum and visibility checks before a task-qualification run is warranted. No solver retuning followed this failure.
