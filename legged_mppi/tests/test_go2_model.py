"""The Go2 MPPI models agree with the robot profile, the Go2 motor order and the Go1 task scenes."""
import unittest

import mujoco
import numpy as np

from whole_body_mppi.control.robots import (
    GO2, GO2_SCENES, JOINT_NAMES, LEGS, flat_ground_tasks, resolve_task_paths)
from whole_body_mppi.control.controllers.base_controller import PACKAGE_ROOT
from whole_body_mppi.control.controllers.mppi_locomanipulation import MPPI_box_push
from whole_body_mppi.utils.tasks import TASKS


def obstacles(model):
    """Colliding geoms that are not part of the robot: type, size, world pose, friction."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return [np.r_[model.geom_type[g], model.geom_size[g], data.geom_xpos[g], data.geom_xmat[g],
                  model.geom_condim[g], model.geom_friction[g]]
            for g in range(model.ngeom)
            if model.geom_contype[g] and model.body(model.body_rootid[model.geom_bodyid[g]]).name != 'trunk']


class Go2ModelTests(unittest.TestCase):
    def test_rollout_and_simulation_scenes(self):
        for path in (GO2.model_path, GO2.sim_path):
            model = mujoco.MjModel.from_xml_path(str(PACKAGE_ROOT / path))
            assert (model.nq, model.nv, model.nu) == (19, 18, 12), path
            # qpos[7:19], the actuators and the Go2 motors share the order FR, FL, RR, RL.
            joints = [model.joint(model.jnt_qposadr.tolist().index(7 + i)).name for i in range(12)]
            actuators = [model.joint(model.actuator_trnid[i, 0]).name for i in range(12)]
            assert joints == list(JOINT_NAMES) and actuators == list(JOINT_NAMES), path
            assert np.isclose(model.body_subtreemass[1], 16.2, atol=0.05), model.body_subtreemass[1]
            # Rollouts must use the gains the hardware runtime sends.
            assert np.allclose(model.actuator_gainprm[:, 0], GO2.kp)
            assert np.allclose(model.actuator_biasprm[:, 1:3], [-GO2.kp, -GO2.kd])
            ranges = model.jnt_range[[model.joint(name).id for name in JOINT_NAMES]]
            assert np.allclose(ranges[:, 0], GO2.action_min) and np.allclose(ranges[:, 1], GO2.action_max)
            assert all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, leg) >= 0 for leg in LEGS)
            for key in ('home', 'sit', 'tune'):
                assert model.key(key).id >= 0

    def test_every_task_has_a_matching_go2_scene(self):
        for task, params in TASKS.items():
            for path in resolve_task_paths(task, params, 'go2'):
                self.assertTrue(path.startswith('models/go2/'), task)
        for go1_path, go2_path in GO2_SCENES.items():
            with self.subTest(scene=go2_path):
                go1, go2 = (mujoco.MjModel.from_xml_path(str(PACKAGE_ROOT / path)) for path in (go1_path, go2_path))
                self.assertEqual((go1.nq, go1.nv, go1.nu, go1.opt.cone), (go2.nq, go2.nv, go2.nu, go2.opt.cone))
                expected, actual = obstacles(go1), obstacles(go2)
                self.assertEqual(len(expected), len(actual))
                # The push box rests 1.5 mm lower, on the floor.
                np.testing.assert_allclose(actual, expected, atol=2e-3)
                # Go2 is the last free body, standing at the same start position as Go1.
                trunk = go2.jnt_qposadr[go2.body('trunk').jntadr[0]]
                self.assertEqual(trunk, go2.nq - 19)
                np.testing.assert_allclose(go2.key('home').qpos[trunk:trunk + 2], go1.key('home').qpos[trunk:trunk + 2])
                self.assertEqual([go2.key(i).name for i in range(go2.nkey)], ['home', 'sit', 'tune'])

    def test_hardware_tasks_stay_on_flat_ground(self):
        # The hardware runtime offers exactly these: its estimator assumes a flat floor.
        self.assertEqual(set(flat_ground_tasks(TASKS)), {
            'stand', 'walk_straight', 'walk_octagon',
            'stand_hw', 'walk_straight_hw', 'walk_octagon_hw', 'teleop_hw'})

    def test_box_push_uses_go2_limits_and_state_layout(self):
        agent = MPPI_box_push('push_box', robot='go2')
        try:
            np.testing.assert_allclose(agent.act_min, GO2.action_min)
            np.testing.assert_allclose(agent.act_max, GO2.action_max)
            data = mujoco.MjData(agent.model)
            mujoco.mj_resetDataKeyframe(agent.model, data, agent.model.key('home').id)
            agent.update(np.r_[data.qpos, data.qvel])
            base = agent.base_qpos_start
            np.testing.assert_allclose(agent.robot_state[:3], data.qpos[base:base + 3])
            np.testing.assert_allclose(agent.box_state[:3], data.qpos[:3])
            self.assertTrue(np.isfinite(agent.eval_best_trajectory()))
            # The push ends when the box is at its target, even with the robot away from body_ref.
            agent.follow_box, agent.goal_index = True, 1
            far = agent.body_ref[:3] + 1.0
            self.assertFalse(agent.goal_reached(far))
            agent.box_state[:2] = agent.x_box_ref[:2] + 0.1
            self.assertTrue(agent.goal_reached(far))
            agent.next_goal()
            self.assertEqual((agent.goal_index, agent.follow_box), (2, False))
            self.assertFalse(agent.goal_reached(far))
        finally:
            agent.shutdown()


if __name__ == '__main__':
    unittest.main()
