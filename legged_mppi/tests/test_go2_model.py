"""The Go2 MPPI models agree with the robot profile and the Go2 motor order."""
import unittest

import mujoco
import numpy as np

from whole_body_mppi.control.robots import GO2, JOINT_NAMES, LEGS
from whole_body_mppi.control.controllers.base_controller import PACKAGE_ROOT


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


if __name__ == '__main__':
    unittest.main()
