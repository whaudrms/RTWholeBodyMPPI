"""Go2 runtime: the linear Kalman filter against MuJoCo ground truth.

The simulated Go2 stands on its PD actuators and sways (crouch and side to side) with
the feet planted. LowState-like signals are made from the simulation: IMU orientation,
body angular velocity, body specific force, foot normal forces. The height is compared
with the geometric height (base over the foot contact points), which is what the filter
measures; the soft MuJoCo feet sink into the floor, which only shifts the simulated base.
"""
import unittest

import mujoco
import numpy as np

from whole_body_mppi.control.robots import GO2, LEGS
from whole_body_mppi.control.controllers.base_controller import PACKAGE_ROOT
from whole_body_mppi.hardware.config import load_config
from whole_body_mppi.hardware.estimator import LegKinematics, LinearKalmanFilter, quat_to_matrix

DT = 0.002


def foot_forces(model, data, foot_geoms):
    forces = np.zeros(4)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        for leg, geom in enumerate(foot_geoms):
            if geom in (contact.geom1, contact.geom2):
                mujoco.mj_contactForce(model, data, i, wrench)
                forces[leg] += wrench[0]
    return forces


def simulate(seconds=5.0, settle=1.0):
    model = mujoco.MjModel.from_xml_path(str(PACKAGE_ROOT / GO2.sim_path))
    model.opt.timestep = DT
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    home = data.qpos[7:19].copy()
    foot_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, leg) for leg in LEGS]
    foot_sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, leg) for leg in LEGS]
    config = load_config().estimator
    lkf = LinearKalmanFilter(config, LegKinematics(PACKAGE_ROOT / GO2.sim_path))
    previous_velocity = data.qvel[:3].copy()
    rows = []
    for k in range(int(seconds / DT)):
        t = k * DT
        sway = max(0.0, t - settle)
        crouch = 0.15 * np.sin(2 * np.pi * 0.7 * sway)
        side = 0.14 * np.sin(2 * np.pi * 0.8 * sway)
        data.ctrl[:] = home + np.tile([side, crouch, -2 * crouch], 4)
        mujoco.mj_step(model, data)
        velocity = data.qvel[:3].copy()  # Free joint: world-frame linear velocity.
        acc_world = (velocity - previous_velocity) / DT
        previous_velocity = velocity
        quat = data.qpos[3:7].copy()
        acc_body = quat_to_matrix(quat).T @ (acc_world + [0.0, 0.0, 9.81])
        estimate = lkf.update(DT, quat, data.qvel[3:6], acc_body, data.qpos[7:19], data.qvel[6:18],
                              foot_forces(model, data, foot_geoms))
        # Geometric height: base over the contact points, a foot radius below the foot centres.
        height = data.qpos[2] - (data.site_xpos[foot_sites, 2].mean() - config.foot_radius)
        rows.append((t, data.qpos[:3].copy(), velocity, estimate.position, estimate.velocity, estimate.contact,
                     height))
    return rows


class EstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = simulate()

    def window(self, start):
        return [row for row in self.rows if row[0] >= start]

    def test_contacts_while_standing(self):
        assert all(row[5].all() for row in self.window(0.5))

    def test_height_matches_geometric_height(self):
        errors = np.array([row[3][2] - row[6] for row in self.window(0.5)])
        assert np.max(np.abs(errors)) < 0.003, np.max(np.abs(errors))

    def test_velocity_tracks_ground_truth(self):
        window = self.window(1.5)
        truth = np.array([row[2] for row in window])
        estimate = np.array([row[4] for row in window])
        rmse = np.sqrt(np.mean((estimate - truth) ** 2, axis=0))
        assert np.max(np.abs(truth[:, 1])) > 0.05  # The sway really moves the base.
        assert np.all(rmse < 0.03), rmse

    def test_horizontal_drift_is_small(self):
        start, end = self.window(0.5)[0], self.rows[-1]
        drift = (end[3][:2] - start[3][:2]) - (end[1][:2] - start[1][:2])
        assert np.linalg.norm(drift) < 0.02, drift


if __name__ == '__main__':
    unittest.main()
