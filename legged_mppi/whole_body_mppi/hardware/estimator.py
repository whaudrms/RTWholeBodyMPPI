"""Base position and velocity from IMU + leg kinematics (port of the real Go2 linear Kalman filter).

State: base position (3), base velocity (3) and the four foot contact points (12), all in
an odometry frame whose z = 0 is the ground under the stance feet. The IMU acceleration
drives the prediction; feet in contact are measured as still points at height 0
(blind, flat ground). Legs without contact get swing_noise_scale times the noise.
The leg kinematics come from the Go2 MuJoCo model MPPI plans with.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from whole_body_mppi.control.robots import LEGS

GRAVITY = np.array([0.0, 0.0, -9.81])


def quat_to_matrix(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class LegKinematics:
    """Foot centres relative to the base, in world-aligned axes, from a Go2 MuJoCo model."""

    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        if self.model.nq != 19 or self.model.nv != 18:
            raise ValueError('expected a floating-base Go2 model (nq 19, nv 18)')
        self.data = mujoco.MjData(self.model)
        self.site_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, leg) for leg in LEGS]
        if min(self.site_ids) < 0:
            raise ValueError(f'model needs foot sites named {LEGS}')
        self._velocity = np.zeros(6)

    def update(self, quat_wxyz, gyro_body, q, dq):
        """Return foot positions, foot linear velocities and foot angular velocities, each (4, 3).

        The base is at the origin with zero linear velocity, so the results are relative
        to the base, expressed in world axes.
        """
        m, d = self.model, self.data
        d.qpos[:3] = 0.0
        d.qpos[3:7] = quat_wxyz
        d.qpos[7:19] = q
        d.qvel[:3] = 0.0
        d.qvel[3:6] = gyro_body  # MuJoCo free-joint angular velocity is in the body frame.
        d.qvel[6:18] = dq
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        positions = d.site_xpos[self.site_ids].copy()
        linear, angular = np.empty((4, 3)), np.empty((4, 3))
        for i, site in enumerate(self.site_ids):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, site, self._velocity, 0)
            angular[i], linear[i] = self._velocity[:3], self._velocity[3:]
        return positions, linear, angular


@dataclass
class Estimate:
    position: np.ndarray        # base position in the odometry frame
    velocity: np.ndarray        # base linear velocity, world axes
    contact: np.ndarray         # bool per foot, FR, FL, RR, RL
    feet: np.ndarray            # (4, 3) estimated contact points


class LinearKalmanFilter:
    N_FEET = 4

    def __init__(self, config, kinematics):
        """config: EstimatorConfig; kinematics: LegKinematics."""
        self.config = config
        self.kinematics = kinematics
        n, nf = 6 + 3 * self.N_FEET, self.N_FEET
        self.n_state, self.n_obs = n, 2 * 3 * nf + nf
        c = np.zeros((self.n_obs, n))
        for i in range(nf):
            c[3 * i:3 * i + 3, 0:3] = np.eye(3)                       # base - foot = -foot offset
            c[3 * i:3 * i + 3, 6 + 3 * i:9 + 3 * i] = -np.eye(3)
            c[3 * nf + 3 * i:3 * nf + 3 * i + 3, 3:6] = np.eye(3)     # base velocity = -foot velocity
            c[6 * nf + i, 6 + 3 * i + 2] = 1.0                        # foot height
        self.c = c
        self.reset()

    def reset(self):
        self.x = np.zeros(self.n_state)
        self.p = 100.0 * np.eye(self.n_state)
        self.initialized = False

    def update(self, dt, quat_wxyz, gyro_body, acc_body, q, dq, foot_force):
        """One filter step with the newest LowState; returns an Estimate."""
        cfg, nf = self.config, self.N_FEET
        dt = float(np.clip(dt, 1e-4, 0.02))
        rotation = quat_to_matrix(quat_wxyz)
        contact = np.asarray(foot_force, dtype=float) > cfg.foot_force_threshold
        feet, feet_velocity, feet_omega = self.kinematics.update(quat_wxyz, gyro_body, q, dq)

        a = np.eye(self.n_state)
        a[0:3, 3:6] = dt * np.eye(3)
        b = np.zeros((self.n_state, 3))
        b[0:3] = 0.5 * dt * dt * np.eye(3)
        b[3:6] = dt * np.eye(3)

        q_diag = np.empty(self.n_state)
        q_diag[0:3] = dt / 20.0 * cfg.imu_process_noise_position
        q_diag[3:6] = dt * 9.81 / 20.0 * cfg.imu_process_noise_velocity
        r_diag = np.empty(self.n_obs)
        r_diag[0:3 * nf] = cfg.foot_sensor_noise_position
        r_diag[3 * nf:6 * nf] = cfg.foot_sensor_noise_velocity
        r_diag[6 * nf:] = cfg.foot_height_sensor_noise

        ps = np.empty(3 * nf)
        vs = np.empty(3 * nf)
        rolling = np.zeros((nf, 3))
        for i in range(nf):
            scale = 1.0 if contact[i] else cfg.swing_noise_scale
            q_diag[6 + 3 * i:9 + 3 * i] = dt * cfg.foot_process_noise_position * scale
            r_diag[3 * i:3 * i + 3] *= scale
            r_diag[3 * nf + 3 * i:3 * nf + 3 * i + 3] *= scale
            r_diag[6 * nf + i] *= scale
            ps[3 * i:3 * i + 3] = -feet[i]
            ps[3 * i + 2] += cfg.foot_radius
            vs[3 * i:3 * i + 3] = -feet_velocity[i]
            if cfg.rolling_contact_compensation and contact[i]:
                # A rolling spherical foot: the contact point is still, the centre moves at omega x (r z).
                rolling[i] = np.cross(feet_omega[i], [0.0, 0.0, cfg.foot_radius])
                vs[3 * i:3 * i + 3] += rolling[i]

        y = np.concatenate((ps, vs, np.zeros(nf)))
        accel = rotation @ np.asarray(acc_body, dtype=float) + GRAVITY
        self.x = a @ self.x + b @ accel
        self.x[6:] += dt * rolling.reshape(-1)
        pm = a @ self.p @ a.T + np.diag(q_diag)
        s = self.c @ pm @ self.c.T + np.diag(r_diag)
        solved = np.linalg.solve(s, np.column_stack((y - self.c @ self.x, self.c)))
        gain_input = pm @ self.c.T
        self.x = self.x + gain_input @ solved[:, 0]
        self.p = (np.eye(self.n_state) - gain_input @ solved[:, 1:]) @ pm
        self.p = 0.5 * (self.p + self.p.T)
        self.initialized = True
        return Estimate(self.x[0:3].copy(), self.x[3:6].copy(), contact, self.x[6:].reshape(nf, 3).copy())
