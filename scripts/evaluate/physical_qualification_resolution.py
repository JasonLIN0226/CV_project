"""Calibration-only rigid limit and timestep refinement for the PushT rail."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pymunk as pm
import physical_qualification_slider as old

sim = old.sim
S, M = old.SHELL, old.PAYLOAD
TOTAL = S + M
Y = (S * old.Y_COG + M * 15.) / TOTAL
MOMENT = old.INERTIA + S * (old.Y_COG - Y)**2 + M * (15. - Y)**2
ATTACH = (0., 15.)


def rigid_state(body):
    point = body.local_to_world(ATTACH)
    local = body.world_to_local(point)
    return np.array([local.x, local.y - 15., 0.])


def rigid_totals(body):
    p, angular, energy = pm.Vec2d(0., 0.), 0., 0.
    for mass, local, inertia in ((S, (0., old.Y_COG), old.INERTIA), (M, ATTACH, 0.)):
        x = body.local_to_world(local)
        v = body.velocity_at_world_point(x)
        p += mass * v
        angular += x.cross(mass * v) + inertia * body.angular_velocity
        energy += .5 * (mass * v.dot(v) + inertia * body.angular_velocity**2)
    return np.array([p.x, p.y, angular, energy])


def rigid_free(sign, work):
    space = pm.Space()
    space.damping = 1.
    space.gravity = (0., 0.)
    body = pm.Body(TOTAL, MOMENT)
    body.center_of_gravity = (0., Y)
    body.position = (0., 0.)
    space.add(body)
    x = body.local_to_world((0., old.Y_COG))
    impulse = pm.Vec2d(60. * sign, 0.)
    body.apply_impulse_at_world_point(impulse, x)
    expected = np.array([impulse.x, impulse.y, x.cross(impulse)])
    totals, states, transfer = [], [], []
    for j in range(501):
        if j:
            space.step(old.DT)
        states.append(rigid_state(body))
        totals.append(rigid_totals(body))
        transfer.append(M * body.velocity_at_world_point(body.local_to_world(ATTACH)).x)
    h, z = np.stack(totals), np.stack(states)
    assert np.isfinite(h).all()
    np.savez_compressed(work/f"isolated_rigid_{sign}.npz", totals=h, rail=z, transferred=transfer)
    m = old.rail_metrics(z)
    m.update(max_p_error=np.linalg.norm(h[:, :2] - expected[:2], axis=1).max(),
             max_l_error=abs(h[:, 2] - expected[2]).max(), peak_ke=h[:, 3].max(),
             initial_ke=h[0, 3], peak_abs_payload_px=np.max(np.abs(transfer)))
    checks = dict(linear=m["max_p_error"] <= 1.e-6, angular=m["max_l_error"] <= .002*60*60,
                  transfer=not sign or m["peak_abs_payload_px"] > .1,
                  energy=m["peak_ke"] <= 1.005*m["initial_ke"] + 1.e-9,
                  slip=m["max_x"] <= (.5 if sign else .001), settled=m["end_speed"] <= .5,
                  transverse=m["max_cross_error"] <= .5, endstop=m["overtravel"] <= 1.)
    return dict(limit="rigid", sign=sign, metrics=m, checks=checks)


def push(which, mode, subdivisions, file):
    rigid = mode == "rigid"
    commands = old.commands(which)
    env = sim.make_env((0., Y if rigid else old.Y_COG))
    plain = sim.make_env((0., old.Y_COG))
    try:
        for obj in (env, plain):
            obj.reset(seed=1729)
            fused = obj is env and rigid
            obj.block.mass = TOTAL if fused else S
            obj.block.moment = MOMENT if fused else old.INERTIA
            sim.place(obj, commands[0], (256., 256.), 0.)
        assert np.isclose(env.dt, .01) and env.control_hz == 10
        rail = None if rigid else old.Rail(env.space, env.block, old.LIMITS[mode])
        old.show_shapes_only(env.space)
        state = (lambda: rigid_state(env.block)) if rigid else rail.state
        advance = env.space.step
        traces, outside, images, poses, differences = [state()], [], [], [], []
        step = env.dt / subdivisions

        def evolve(dt):
            assert dt == env.dt
            for _ in range(subdivisions):
                advance(step)
                if rail is not None:
                    rail.resolve(step)
                traces.append(state())
                coords = np.vstack([sim.keypoints(env), np.asarray(env.agent.position)])
                outside.append(not bool(((coords >= 0.) & (coords <= 512.)).all()))

        def observe(image):
            assert image.shape == (96, 96, 3) and image.dtype == np.uint8
            differences.append(int(np.count_nonzero(image != old.reference_image(plain, env))))
            images.append(image.copy())
            poses.append([*env.block.position, env.block.angle])

        env.space.step = evolve
        observe(env.get_obs())
        hits = 0
        for action in commands[1:]:
            observe(env.step(action)[0])
            hits += int(env.n_contact_points > 0)
        z, poses, images = np.stack(traces), np.asarray(poses), np.stack(images)
        assert np.isfinite(poses).all() and len(z) == 1 + 10 * subdivisions * (len(poses)-1)
        metrics = old.rail_metrics(z)
        residual = np.diff(z[:, 0]) - step * z[:-1, 2]
        metrics.update(dt=step, substeps=len(z)-1, contact_clocks=hits,
                       position_defect=residual.sum(), max_step_defect=np.abs(residual).max(),
                       direct_residual=None if rigid else rail.max_impulse_residual,
                       total_abs_impulse=None if rigid else rail.abs_impulse,
                       peak_image_difference=max(differences), frames=len(images),
                       end_pose=poses[-1].tolist(), end_heading_degrees=np.degrees(poses[-1, 2]),
                       space_damping=env.space.damping)
        if mode == "weak" and which != "top":
            slip = (1 if which == "right" else -1) * metrics["end_x"] >= 3.
        else:
            slip = metrics["max_x"] <= .5
        checks = dict(contact=bool(hits), bounds=not any(outside), slip=slip,
                      settled=metrics["end_speed"] <= .5, transverse=metrics["max_cross_error"] <= 1.,
                      endstop=metrics["overtravel"] <= 2., identical_geometry_only=not any(differences))
        if not rigid:
            checks["friction"] = rail.max_impulse_residual <= 1.e-8
        np.savez_compressed(file, rgb=images, commands=commands[1:])
        np.savez_compressed(file.parent.parent/"diagnostics"/file.name,
                            poses=poses, rail=z, mismatches=differences, bounds=outside)
        row = dict(file=file.name, sha256=old.digest(file), mode=mode, direction=which,
                   subdivisions=subdivisions, metrics=metrics, checks=checks)
        clock = np.column_stack([poses, z[::10*subdivisions, 0]])
        return row, clock, (images[0], commands[1:])
    finally:
        env.close()
        plain.close()


def compare(a, b):
    delta = a - b
    position = np.linalg.norm(delta[:, :2], axis=1).max()
    yaw = np.abs(np.degrees(delta[:, 2])).max()
    slide = np.abs(delta[:, 3]).max()
    return dict(shell_px=position, degrees=yaw, slide_px=slide,
                checks=dict(shell=position <= 1., heading=yaw <= .5, slide=slide <= .5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    plan = args.out/"plan.json"
    config = json.loads(plan.read_text())
    assert config["version"] == "rail-resolution-development-v1"
    public, diag = args.work/"observations", args.work/"diagnostics"
    for d in (public, diag):
        d.mkdir(parents=True, exist_ok=False)
    modes, mesh = config["branches"], config["substeps"]
    assert mesh[-2:] == config["fine_pair"] == [10, 20]
    free = [old.free(m, s, diag) for m in old.LIMITS for s in (-1, 0, 1)]
    free.extend(rigid_free(sign, diag) for sign in (-1, 0, 1))
    paths = [plan, Path(config["original"]), Path(__file__), Path(old.__file__), Path(sim.__file__)]
    report = dict(job=job, hashes={f.name if f != plan else "new_plan":old.digest(f) for f in paths},
                  center_y=Y, inertia=MOMENT, scratch=str(args.work), isolated=free,
                  pushed=[], comparisons=[], matched={})
    order = iter(np.random.default_rng(1729).permutation(len(config["directions"])*len(mesh)*len(modes)))
    for direction in config["directions"]:
        shared = None
        same = True
        for mode in modes:
            previous = None
            for n in mesh:
                rec, trace, inputs = push(direction, mode, n, public/f"scene_{next(order):03d}.npz")
                report["pushed"].append(rec)
                print(direction, mode, n, rec["metrics"]["end_x"], rec["checks"])
                if shared is None:
                    shared = inputs
                same &= all(np.array_equal(x, y) for x, y in zip(shared, inputs))
                if previous is not None:
                    check = compare(previous[1], trace)
                    report["comparisons"].append(dict(direction=direction, mode=mode,
                                                      from_n=previous[0], to_n=n, **check))
                previous = n, trace
        report["matched"][direction] = same
    passed = lambda rows: all(all(row["checks"].values()) for row in rows)
    report["free_pass"] = passed(free)
    report["fine_checks"] = {}
    for m in modes:
        fine = [r for r in report["pushed"] if r["mode"] == m and r["subdivisions"] in mesh[-2:]]
        pairs = [r for r in report["comparisons"] if r["mode"] == m and r["to_n"] == mesh[-1]]
        report["fine_checks"][m] = dict(native=passed(fine), convergence=passed(pairs))
    base = report["free_pass"] and all(report["matched"].values())
    for m in ("locked", "rigid"):
        report[f"weak_vs_{m}"] = base and all(all(report["fine_checks"][k].values()) for k in ("weak", m))
    with (args.out/f"resolution_{job}.json").open("x") as f:
        json.dump(report, f, default=lambda v:v.item(), indent=2, allow_nan=False)
        f.write("\n")
    print(report["free_pass"], report["matched"], report["fine_checks"])


if __name__ == "__main__":
    main()
