"""A Panda holding an unlocked robosuite door. Runtime commands act on robot motors only."""

import numpy as np
import mujoco
import robosuite
from scipy.spatial.transform import Rotation


class DoorGripper:
    def __init__(self, seed):
        self.env = robosuite.make(
            "Door", robots="Panda", use_latch=False, use_camera_obs=False, use_object_obs=False,
            has_renderer=False, has_offscreen_renderer=False, hard_reset=False, initialization_noise=None, seed=seed)
        self.model = m = self.env.sim.model._model
        self.data = self.env.sim.data._data
        acts = [m.actuator(i).name for i in range(m.nu)]
        self.arm = np.array([next(i for i, n in enumerate(acts) if n.endswith(f"torq_j{j}")) for j in range(1, 8)])
        self.fingers = np.array([i for i, n in enumerate(acts) if "finger" in n])
        arm_joints = m.actuator_trnid[self.arm, 0]
        self.qadr = m.jnt_qposadr[arm_joints]
        self.dof = m.jnt_dofadr[arm_joints]
        self.limits = m.jnt_range[arm_joints].T
        self.finger_q = m.jnt_qposadr[m.actuator_trnid[self.fingers, 0]]
        self.grip = next(i for i in range(m.nsite) if m.site(i).name.endswith("grip_site"))
        self.hinge = m.joint(self.env.door.joints[0]).id
        self.angle_index = m.jnt_qposadr[self.hinge]
        self.handle = m.geom("Door_handle").id
        self.finger_side = np.zeros(m.ngeom, int)
        for i in range(m.ngeom):
            n = m.geom(i).name or ""
            if "finger1_" in n:
                self.finger_side[i] = 1
            if "finger2_" in n:
                self.finger_side[i] = 2
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros_like(self.jp)
        self.dt = m.opt.timestep
        self.substeps = round(0.05 / self.dt)
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.renderer = None
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.geomgroup[1] = 1

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, self.state_spec))
        mujoco.mj_getState(self.model, self.data, state, self.state_spec)
        return state

    def restore(self, state):
        mujoco.mj_setState(self.model, self.data, state, self.state_spec)
        mujoco.mj_forward(self.model, self.data)

    def angle(self):
        """Simulator readout reserved for outcome scoring and reset validation."""
        return float(self.data.qpos[self.angle_index])

    def set_mechanics(self, friction, damping):
        d = self.model.jnt_dofadr[self.hinge]
        self.model.dof_frictionloss[d] = friction
        self.model.dof_damping[d] = damping

    def obs(self):
        pos = self.data.site_xpos[self.grip] - self.origin
        return float(pos @ self.tangent)

    def camera(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=96, width=96)
        self.renderer.update_scene(self.data, camera="agentview", scene_option=self.options)
        return self.renderer.render().copy()

    def aperture(self):
        return float(np.abs(self.data.qpos[self.finger_q]).sum())

    def other_contact(self):
        for c in self.data.contact:
            if self._robot_fixture_contact(c):
                if self.handle not in (c.geom1, c.geom2) or not (self.finger_side[c.geom1] | self.finger_side[c.geom2]):
                    return True
        return False

    def contacts(self):
        sides = 0
        for c in self.data.contact:
            if c.geom1 == self.handle:
                sides |= self.finger_side[c.geom2]
            elif c.geom2 == self.handle:
                sides |= self.finger_side[c.geom1]
        return int(sides)

    def _robot_fixture_contact(self, contact):
        a, b = (self.model.geom(i).name or "" for i in (contact.geom1, contact.geom2))
        return ((a.startswith("Door_") and b.startswith(("robot", "gripper"))) or
                (b.startswith("Door_") and a.startswith(("robot", "gripper"))))

    def _jacobian(self):
        mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, self.grip)
        return self.jp[:, self.dof], self.jr[:, self.dof]

    def _place_hand(self, pos, rotation, initial):
        d = self.data
        d.qpos[self.qadr] = initial
        for _ in range(180):
            mujoco.mj_forward(self.model, d)
            translation = pos - d.site_xpos[self.grip]
            turn = Rotation.from_matrix(rotation @ d.site_xmat[self.grip].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(translation) < 0.0004 and np.linalg.norm(turn) < 0.008:
                break
            jp, jr = self._jacobian()
            jac = np.vstack((jp, 0.2 * jr))
            err = np.r_[translation, 0.2 * turn]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0004 * np.eye(6), err)
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + np.clip(dq, -0.15, 0.15), *self.limits)
        mujoco.mj_forward(self.model, d)
        err_pos = np.linalg.norm(pos - d.site_xpos[self.grip])
        err_rot = Rotation.from_matrix(rotation @ d.site_xmat[self.grip].reshape(3, 3).T).magnitude()
        return float(err_pos + 0.1 * err_rot), d.qpos[self.qadr].copy()

    def place(self):
        """Common geometric initialization at the handle, before hidden parameters or control decisions."""
        self.env.reset()
        d = self.data
        d.qpos[self.angle_index] = 0.04
        d.qpos[self.finger_q] = self.model.actuator_ctrlrange[self.fingers][[0, 1], [1, 0]]
        mujoco.mj_forward(self.model, d)
        initial = d.qpos[self.qadr].copy()
        handle = d.geom_xpos[self.handle].copy()
        normal = d.geom_xmat[self.handle].reshape(3, 3)[:, 1]
        up = np.array([0., 0., 1.])
        choices = []
        for pitch in (0., 0.50, 0.85):
            approach = np.cos(pitch) * normal - np.sin(pitch) * up
            jaw = np.sin(pitch) * normal + np.cos(pitch) * up
            for x in (jaw, -jaw):
                rotation = np.column_stack((x, np.cross(approach, x), approach))
                err, q = self._place_hand(handle, rotation, initial)
                foreign = sum(self._robot_fixture_contact(c) for c in d.contact)
                choices.append((foreign, err, q, rotation))
        eligible = [v for v in choices if v[1] <= 0.003] or choices
        collisions, err, q, self.rotation = min(eligible, key=lambda v: (v[0], v[1]))
        if err > 0.003:
            raise RuntimeError(f"Grasp initialization inverse-kinematics error {err:.5f}")
        d.qpos[self.qadr] = q
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0
        mujoco.mj_forward(self.model, d)
        lever = handle - d.xanchor[self.hinge]
        self.radius = np.linalg.norm(lever[:2])
        self.tangent = np.cross(np.array([0., 0., 1.]), lever) / self.radius
        self.origin = d.site_xpos[self.grip].copy()
        return self.snapshot()

    def step(self, forward_force=0., hold=None):
        """Apply a tangential force or hold a position using a Cartesian impedance controller."""
        d = self.data
        self.last_work = 0.
        for substep in range(self.substeps):
            if substep % 4 == 0:
                jp, jr = self._jacobian()
                v = jp @ d.qvel[self.dof]
                omega = jr @ d.qvel[self.dof]
                pos = d.site_xpos[self.grip] - self.origin
                s, v_s = pos @ self.tangent, v @ self.tangent
                normal_pos = pos - s * self.tangent
                normal_v = v - v_s * self.tangent
                along = forward_force if hold is None else np.clip(550. * (hold - s) - 40. * v_s, -15., 15.)
                force = self.tangent * along - 650. * normal_pos - 35. * normal_v
                rot = d.site_xmat[self.grip].reshape(3, 3)
                rotation_error = np.cross(rot.T, self.rotation.T).sum(axis=0) / 2
                torque = jp.T @ force + jr.T @ (35. * rotation_error - 3. * omega)
                torque += d.qfrc_bias[self.dof] - 1.0 * d.qvel[self.dof]
                d.ctrl[self.arm] = np.clip(torque, *self.model.actuator_ctrlrange[self.arm].T)
                d.ctrl[self.fingers] = 0.
            mujoco.mj_step(self.model, d)
            self.last_work += float(np.maximum(d.actuator_force[self.arm] * d.qvel[self.dof], 0).sum()) * self.dt
        mujoco.mj_forward(self.model, d)
        return self.obs()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()
