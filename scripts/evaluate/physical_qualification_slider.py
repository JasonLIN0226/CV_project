"""Small deterministic mechanics checks only. No controller training or task evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pymunk as pm
import pusht_cog_cue as sim

Y_COG = (3600*15 + 2700*75) / 6300
SHELL = .6
PAYLOAD = .4
INERTIA = SHELL * sum(
    w*h*((w*w+h*h)/12 + (y-Y_COG)**2) / 6300
    for w, h, y in ((120., 30., 15.), (30., 90., 75.))
)
LIMITS = {"weak": 75., "locked": 100000.}
DT = .001


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def com(b):
    return b.local_to_world(b.center_of_gravity)


def totals(shell, payload):
    p = pm.Vec2d(0., 0.)
    l, ke = 0., 0.
    for b in (shell, payload):
        mv = b.mass * b.velocity
        p += mv
        l += com(b).cross(mv) + b.moment*b.angular_velocity
        ke += .5 * (mv.dot(b.velocity) + b.moment*b.angular_velocity**2)
    return np.array([p.x, p.y, l, ke])


class Rail:
    def __init__(self, space, shell, force):
        self.shell = shell
        self.force = force
        self.mass = pm.Body(PAYLOAD, 1.)
        self.mass.position = shell.local_to_world((0., 15.))
        self.groove = pm.GrooveJoint(shell, self.mass, (-35., 15.), (35., 15.), (0., 0.))
        self.groove.collide_bodies = False
        space.add(self.mass, self.groove)
        self.max_impulse_residual = 0.
        self.abs_impulse = 0.

    def state(self):
        pos = self.mass.position
        local = self.shell.world_to_local(pos)
        u = self.mass.velocity - self.shell.velocity_at_world_point(pos)
        return np.array([local.x, local.y-15., u.dot(self.shell.rotation_vector)])

    def resolve(self, dt):
        shell, mass = self.shell, self.mass
        tangent, pos = shell.rotation_vector, mass.position
        lever = (pos-com(shell)).cross(tangent)
        u = (mass.velocity - shell.velocity_at_world_point(pos)).dot(tangent)
        k = 1/mass.mass + 1/shell.mass + lever**2/shell.moment
        j = max(-self.force*dt, min(self.force*dt, -u/k))
        before = totals(shell, mass)
        mass.apply_impulse_at_world_point(tangent * j, pos)
        shell.apply_impulse_at_world_point(tangent * -j, pos)
        change = totals(shell, mass) - before
        self.abs_impulse += abs(j)
        self.max_impulse_residual = max(self.max_impulse_residual, float(np.abs(change[:3]).max()))
        assert change[3] <= 1e-8
        return j


def rail_metrics(z):
    assert np.isfinite(z).all()
    return dict(end_x=float(z[-1, 0]), max_x=float(np.abs(z[:, 0]).max()),
                max_cross_error=float(np.abs(z[:, 1]).max()), end_speed=float(abs(z[-1, 2])),
                overtravel=float(max(0., np.abs(z[:, 0]).max()-35.)))


def free(mode, sign, work):
    space = pm.Space()
    space.damping = 1.
    space.gravity = (0, 0)
    space.iterations = 50
    main = pm.Body(SHELL, INERTIA)
    main.center_of_gravity = (0., Y_COG)
    main.position = (0., 0.)
    space.add(main)
    rail = Rail(space, main, LIMITS[mode])
    main.apply_impulse_at_world_point((60.*sign, 0.), com(main))
    h0 = totals(main, rail.mass)
    h = [h0]
    z = [rail.state()]
    transfer = []
    for _ in range(500):
        rail.resolve(DT)
        space.step(DT)
        h.append(totals(main, rail.mass))
        z.append(rail.state())
        transfer.append(rail.mass.mass*rail.mass.velocity.x)
    z, h = np.stack(z), np.stack(h)
    np.savez_compressed(work/f"isolated_{mode}_{sign}.npz", totals=h, rail=z, transferred=transfer)
    assert np.isfinite(h).all()
    metrics = rail_metrics(z)
    metrics.update(max_p_error=float(np.linalg.norm(h[:, :2]-h0[:2], axis=1).max()),
                   max_l_error=float(np.abs(h[:, 2]-h0[2]).max()), initial_ke=float(h0[3]),
                   peak_ke=float(h[:, 3].max()), final_ke=float(h[-1, 3]),
                   direct_residual=rail.max_impulse_residual, total_abs_impulse=rail.abs_impulse,
                   peak_abs_payload_px=float(np.abs(transfer).max()))
    if sign == 0:
        moved = metrics["max_x"] <= .001
    elif mode == "weak":
        moved = -sign * metrics["end_x"] >= 3.
    else:
        moved = metrics["max_x"] <= .5
    checks = dict(linear=metrics["max_p_error"] <= 1.e-6, angular=metrics["max_l_error"] <= .002*60*60,
                  friction=metrics["direct_residual"] <= 1.e-8,
                  transfer=not sign or (metrics["peak_abs_payload_px"] > .1 and rail.abs_impulse > .1),
                  energy=metrics["peak_ke"] <= 1.005*metrics["initial_ke"]+1.e-9,
                  slip=moved, settled=metrics["end_speed"] <= .5,
                  transverse=metrics["max_cross_error"] <= .5, endstop=metrics["overtravel"] <= 1.)
    return dict(limit=mode, sign=sign, metrics=metrics, checks=checks)
def commands(which):
    if which == "top":
        normal = np.array([0., 1.])
        contact = np.array([256., 181.])
    else:
        s = 1 if which == "left" else -1
        normal = np.array([s, 0.])
        contact = np.array([256.-s*75., 211.])
    offsets = np.r_[np.linspace(-40., 0., 8), np.linspace(0., 60., 11)[1:],
                    np.linspace(60., -40., 7)[1:], np.full(24, -40.)]
    return contact + offsets[:, None]*normal
def show_shapes_only(space):
    draw = space.debug_draw

    def shapes(options):
        flags = options.flags
        try:
            options.flags = pm.SpaceDebugDrawOptions.DRAW_SHAPES
            return draw(options)
        finally:
            options.flags = flags
    space.debug_draw = shapes


def reference_image(plain, source):
    for a, b in ((plain.block, source.block), (plain.agent, source.agent)):
        a.angle = b.angle
        a.position = b.position
        plain.space.reindex_shapes_for_body(a)
    plain._last_action = getattr(source, "_last_action", None)
    return plain.get_obs()


def push(which, mode, file):
    pts = commands(which)
    env = sim.make_env((0., Y_COG))
    plain = sim.make_env((0., Y_COG))
    for e in (env, plain):
        e.reset(seed=1729)
        e.block.mass, e.block.moment = SHELL, INERTIA
        sim.place(e, pts[0], (256., 256.), 0.)
    try:
        rail = Rail(env.space, env.block, LIMITS[mode])
        show_shapes_only(env.space)
        original = env.space.step
        traces, poses, images, outside, different = [rail.state()], [], [], [], []
        hit = 0

        def evolve(dt):
            original(dt)
            rail.resolve(dt)
            traces.append(rail.state())
            all_xy = np.vstack([sim.keypoints(env), np.asarray(env.agent.position)])
            outside.append(not bool(((all_xy >= 0.) & (all_xy <= 512.)).all()))

        def collect(im):
            assert im.dtype == np.uint8 and im.shape == (96, 96, 3)
            expected = reference_image(plain, env)
            different.append(int(np.count_nonzero(im != expected)))
            images.append(im.copy())
            poses.append([*env.block.position, env.block.angle])

        env.space.step = evolve
        collect(env.get_obs())
        for action in pts[1:]:
            collect(env.step(action)[0])
            hit += int(env.n_contact_points > 0)
        z, poses, images = np.stack(traces), np.array(poses), np.stack(images)
        assert np.isfinite(poses).all()
        metrics = rail_metrics(z)
        metrics.update(contact_clocks=hit, peak_image_difference=max(different), n_checked=len(different),
                       direct_residual=rail.max_impulse_residual, total_abs_impulse=rail.abs_impulse,
                       dt=env.dt, space_damping=env.space.damping, steps=len(z)-1,
                       end_pose=poses[-1].tolist(), end_heading_degrees=float(np.degrees(poses[-1, 2])))
        if mode == "locked" or which == "top":
            moved = metrics["max_x"] <= .5
        else:
            moved = (1 if which == "right" else -1) * metrics["end_x"] >= 3.
        checks = dict(contact=bool(hit), bounds=not any(outside), slip=moved,
                      friction=metrics["direct_residual"] <= 1.e-8,
                      settled=metrics["end_speed"] <= .5,
                      transverse=metrics["max_cross_error"] <= 1., endstop=metrics["overtravel"] <= 2.,
                      identical_geometry_only=not any(different))
        np.savez_compressed(file, rgb=images, commands=pts[1:])
        np.savez_compressed(file.parent.parent/"diagnostics"/file.name,
                            poses=poses, rail=z, mismatches=different, bounds=outside)
        return dict(file=file.name, sha256=digest(file), limit=mode, direction=which, metrics=metrics, checks=checks)
    finally:
        env.close()
        plain.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    plan = args.out/"plan.json"
    assert json.loads(plan.read_text())["version"] == "mechanics-only-slider-v1"
    public, diagnostic = args.work/"observations", args.work/"diagnostics"
    for path in (public, diagnostic):
        path.mkdir(exist_ok=False)
    report = dict(job_id=job, protocol_sha256=digest(plan), code_sha256=digest(Path(__file__)),
                  scratch=str(args.work), moment=INERTIA, cog_y=Y_COG, limits=LIMITS)
    report["isolated"] = [free(kind, sign, diagnostic) for kind in LIMITS for sign in (-1, 0, 1)]
    for rec in report["isolated"]:
        print("isolated", rec["limit"], rec["sign"], rec["metrics"]["end_x"], rec["checks"])
    order = iter(np.random.default_rng(1729).permutation(6))
    observed = []
    initial_matches = {}
    for direction in ("left", "right", "top"):
        pair = []
        for kind in LIMITS:
            file = public/f"scene_{next(order):02d}.npz"
            record = push(direction, kind, file)
            observed.append(record)
            print("push", direction, kind, record["metrics"], record["checks"])
            with np.load(file) as z:
                assert set(z.files) == {"rgb", "commands"}
                pair.append((z["rgb"][0], z["commands"]))
        initial_matches[direction] = all(np.array_equal(x, y) for x, y in zip(*pair))
    report["pushed"] = observed
    report["matched_reset_commands"] = initial_matches
    report["pass"] = all(initial_matches.values()) and all(
        all(rec["checks"].values()) for rec in report["isolated"] + report["pushed"])
    with (args.out/f"mechanics_{job}.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False, default=lambda v: v.item())
        f.write("\n")
    print("passed all checks", report["pass"])


if __name__ == "__main__":
    main()
