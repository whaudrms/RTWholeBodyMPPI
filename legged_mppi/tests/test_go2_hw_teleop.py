"""Go2 teleop: remote stick parsing, the stick -> target pose mapping and the pose tracking task."""
import struct
import tempfile
import unittest

import mujoco
import numpy as np
import yaml

from whole_body_mppi.control.robots import GO2
from whole_body_mppi.control.tasks.base import PACKAGE_ROOT
from whole_body_mppi.control.tasks.locomotion import LocomotionController
from whole_body_mppi.hardware.config import DEFAULT_CONFIG_PATH, load_config
from whole_body_mppi.hardware.teleop import StickTeleop, apply_deadzone, remote_sticks

CONFIG = load_config().teleop


def remote_frame(lx=0.0, rx=0.0, ry=0.0, l2=0.0, ly=0.0, keys=0):
    """40-byte LowState.wireless_remote: head[2], keys uint16, lx, rx, ry, L2, ly, idle[16]."""
    return struct.pack('<2BH5f16x', 0x55, 0xAA, keys, lx, rx, ry, l2, ly)


def drive(teleop, sticks, seconds, base=None, dt=0.01):
    """Step the teleop; the base follows the target exactly unless a fixed base (x, y, yaw) is given."""
    for _ in range(round(seconds / dt)):
        x, y, yaw = teleop.target if base is None else base
        teleop.step(dt, sticks, (x, y), yaw)
    return teleop.target.copy()


def armed_teleop(x=0.0, y=0.0, yaw=0.0):
    teleop = StickTeleop(CONFIG)
    teleop.reset(x, y, yaw)
    drive(teleop, (0, 0, 0), 0.01)
    return teleop


class RemoteTests(unittest.TestCase):
    def test_stick_layout(self):
        frame = remote_frame(lx=0.5, rx=-0.25, ry=0.1, l2=0.9, ly=1.0, keys=0x0120)
        assert len(frame) == 40
        assert np.allclose(remote_sticks(frame), [0.5, 1.0, -0.25])
        assert np.allclose(remote_sticks(remote_frame(lx=float('nan'), ly=float('inf'))), 0.0)
        assert np.allclose(remote_sticks(bytes(40)), 0.0)

    def test_deadzone(self):
        assert apply_deadzone(0.05, 0.08) == 0.0 and apply_deadzone(-0.08, 0.08) == 0.0
        assert apply_deadzone(1.0, 0.08) == 1.0 and apply_deadzone(-1.0, 0.08) == -1.0
        assert abs(apply_deadzone(0.54, 0.08) - 0.5) < 1e-9
        assert apply_deadzone(float('nan'), 0.08) == 0.0


class StickTeleopTests(unittest.TestCase):
    def test_sticks_count_only_after_centring(self):
        teleop = StickTeleop(CONFIG)
        teleop.reset(0.1, 0.2, 0.3)
        assert np.allclose(drive(teleop, (0, 1, 0), 1.0), [0.1, 0.2, 0.3]) and not teleop.armed
        drive(teleop, (0, 0, 0), 0.01)
        assert teleop.armed
        assert drive(teleop, (0, 1, 0), 0.1)[0] > 0.1

    def test_directions_and_speeds(self):
        """ly forward, lx right, rx clockwise; full tilt moves at the configured speed."""
        assert np.allclose(drive(armed_teleop(), (0, 1, 0), 1.0), [CONFIG.max_speed_x, 0, 0])
        assert np.allclose(drive(armed_teleop(), (0, -1, 0), 1.0), [-CONFIG.max_speed_x, 0, 0])
        assert np.allclose(drive(armed_teleop(), (1, 0, 0), 1.0), [0, -CONFIG.max_speed_y, 0])
        assert np.allclose(drive(armed_teleop(), (0, 0, 1), 0.5), [0, 0, -0.5 * CONFIG.max_yaw_rate])
        teleop = armed_teleop()
        drive(teleop, (0, 1, -1), 0.01)
        assert np.allclose(teleop.velocity, [CONFIG.max_speed_x, 0, CONFIG.max_yaw_rate])

    def test_translation_is_in_the_target_heading(self):
        assert np.allclose(drive(armed_teleop(yaw=np.pi / 2), (0, 1, 0), 1.0),
                           [0, CONFIG.max_speed_x, np.pi / 2], atol=1e-9)

    def test_target_stays_near_the_robot(self):
        target = drive(armed_teleop(), (0, 1, 0), 5.0, base=(0, 0, 0))
        assert abs(np.linalg.norm(target[:2]) - CONFIG.max_lead) < 1e-9
        target = drive(armed_teleop(), (0, 0, 1), 5.0, base=(0, 0, 0))
        assert abs(target[2] + CONFIG.max_yaw_lead) < 1e-9

    def test_released_sticks_hold_the_target(self):
        teleop = armed_teleop()
        moved = drive(teleop, (0.5, 0.7, 0.3), 1.0)
        assert np.allclose(drive(teleop, (0, 0, 0), 2.0), moved) and np.allclose(teleop.velocity, 0)

    def test_yaw_turns_past_pi_without_a_jump(self):
        target = drive(armed_teleop(yaw=3.0), (0, 0, -1), 1.0)
        assert abs(target[2] - (3.0 + CONFIG.max_yaw_rate)) < 1e-9


class ConfigTests(unittest.TestCase):
    def test_teleop_settings_are_checked(self):
        data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
        for bad, message in (({'deadzone': 0.6}, 'deadzone'), ({'max_lead': 0.0}, 'max_lead')):
            changed = {**data, 'teleop': {**data['teleop'], **bad}}
            with tempfile.NamedTemporaryFile('w', suffix='.yml') as handle:
                yaml.safe_dump(changed, handle)
                handle.flush()
                with self.assertRaisesRegex(ValueError, message):
                    load_config(handle.name)


class PoseTrackingTaskTests(unittest.TestCase):
    def test_goal_pose_sets_the_reference_and_update_keeps_the_yaw(self):
        agent = LocomotionController(task='teleop_hw', robot='go2')
        try:
            assert agent.pose_tracking and agent.gait_scheduler.type == 'walk_fast'
            agent.set_goal_pose(0.3, -0.2, 1.0, (0.1, 0.0, 0.2))
            quat = [np.cos(0.5), 0, 0, np.sin(0.5)]
            assert np.allclose(agent.body_ref[:3], [0.3, -0.2, 0.27]) and np.allclose(agent.body_ref[3:7], quat)
            assert np.allclose(agent.body_ref[7:9], [0.1, 0.0]) and agent.body_ref[12] == 0.2

            model = mujoco.MjModel.from_xml_path(str(PACKAGE_ROOT / GO2.sim_path))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
            action = agent.update(np.concatenate([data.qpos, data.qvel]))
            assert action.shape == (12,) and np.isfinite(action).all()
            assert np.allclose(agent.body_ref[3:7], quat)  # not replaced by the heading toward the goal
            agent.next_goal()
            assert agent.goal_index == 0 and not agent.task_success
            with self.assertRaises(ValueError):
                agent.set_goal_pose(0.0, 0.0, float('nan'))
        finally:
            agent.shutdown()

    def test_waypoint_tasks_refuse_goal_poses(self):
        agent = LocomotionController(task='stand_hw', robot='go2')
        try:
            assert not agent.pose_tracking
            with self.assertRaises(ValueError):
                agent.set_goal_pose(0.0, 0.0, 0.0)
        finally:
            agent.shutdown()


if __name__ == '__main__':
    unittest.main()
