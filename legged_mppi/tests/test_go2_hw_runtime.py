"""Go2 runtime: settings, task frame, shared records, the 500 Hz loop and the MPPI process loop (no DDS)."""
import multiprocessing as mp
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

import mujoco
import numpy as np
import yaml

from whole_body_mppi.control.robots import GO2, JOINT_NAMES
from whole_body_mppi.control.controllers.base_controller import PACKAGE_ROOT
from whole_body_mppi.hardware import mppi_worker
from whole_body_mppi.hardware.config import DEFAULT_CONFIG_PATH, load_config
from whole_body_mppi.hardware.estimator import LegKinematics
from whole_body_mppi.hardware.fsm import Command, Mode
from whole_body_mppi.hardware.runtime import KeyboardCommands, LowLevelLoop
from whole_body_mppi.hardware.shared import STATE_FIELDS, STATUS_FIELDS, TARGET_FIELDS, SharedRecord
from whole_body_mppi.hardware.state import TaskFrame, observation
from whole_body_mppi.hardware.unitree_io import LowStateSample

CONFIG = load_config()
STAND_POSE = np.asarray(CONFIG.stand.pose)


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class ConfigTests(unittest.TestCase):
    def write(self, data):
        handle = tempfile.NamedTemporaryFile('w', suffix='.yml', delete=False)
        yaml.safe_dump(data, handle)
        handle.close()
        return handle.name

    def test_defaults_and_robot_gains(self):
        assert (CONFIG.mppi_kp, CONFIG.mppi_kd) == (GO2.kp, GO2.kd)
        assert CONFIG.joint_lower == GO2.action_min and len(CONFIG.stand.pose) == 12

    def test_rejects_bad_files(self):
        data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
        missing = {**data, 'mppi': {k: v for k, v in data['mppi'].items() if k != 'max_tilt'}}
        with self.assertRaisesRegex(ValueError, 'max_tilt'):
            load_config(self.write(missing))
        outside = {**data, 'stand': {**data['stand'], 'pose': [0.0, 0.8, -0.5]}}
        with self.assertRaisesRegex(ValueError, 'joint limits'):
            load_config(self.write(outside))

    def test_height_offset_matches_the_rollout_model(self):
        """A standing robot's estimate must map onto the height the MPPI rollout model rests at."""
        path = PACKAGE_ROOT / GO2.model_path
        model = mujoco.MjModel.from_xml_path(str(path))
        model.opt.timestep = 0.002
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        data.qpos[7:19] = data.ctrl[:] = STAND_POSE
        for _ in range(1500):
            mujoco.mj_step(model, data)
        feet, _, _ = LegKinematics(path).update(data.qpos[3:7], data.qvel[3:6], data.qpos[7:19], data.qvel[6:18])
        geometric = -feet[:, 2].mean() + CONFIG.estimator.foot_radius
        assert abs((data.qpos[2] - geometric) - CONFIG.height_offset) < 0.002, data.qpos[2] - geometric


class TaskFrameTests(unittest.TestCase):
    def test_frame_follows_the_start_pose(self):
        frame = TaskFrame.at_pose([2.0, 1.0, 0.3], yaw_quat(np.pi / 2), height_offset=-0.01)
        assert np.allclose(frame.position([2.0, 2.0, 0.3]), [1.0, 0.0, 0.29])
        assert np.allclose(frame.orientation(yaw_quat(np.pi / 2)), [1, 0, 0, 0])
        assert np.allclose(frame.vector([0.0, 0.5, 0.1]), [0.5, 0.0, 0.1])

    def test_observation_layout(self):
        frame = TaskFrame([0.0, 0.0], 0.0, 0.0)
        q, dq, gyro = np.arange(12.0), -np.arange(12.0), np.array([0.1, 0.2, 0.3])
        obs = observation(frame, [0, 0, 0.3], [1, 0, 0, 0], [0.4, 0.5, 0.6], gyro, q, dq)
        assert obs.shape == (37,)
        assert np.allclose(obs[7:19], q) and np.allclose(obs[19:22], [0.4, 0.5, 0.6])
        assert np.allclose(obs[22:25], gyro) and np.allclose(obs[25:], dq)


def _child_write(record):
    record.write(q=np.arange(12.0), sequence=3.0)


class SharedRecordTests(unittest.TestCase):
    def test_roundtrip_across_processes(self):
        ctx = mp.get_context('spawn')
        record = SharedRecord(ctx, TARGET_FIELDS)
        process = ctx.Process(target=_child_write, args=(record,))
        process.start()
        process.join(timeout=20)
        values = record.read()
        assert values['sequence'] == 3.0 and np.allclose(values['q'], np.arange(12.0))
        with self.assertRaises(KeyError):
            record.write(unknown=1.0)


class KeyboardTests(unittest.TestCase):
    def test_single_keys_only(self):
        command = KeyboardCommands.command_for
        self.assertEqual(command('2'), Command.STAND)
        self.assertEqual(command('4'), Command.MPPI)
        self.assertEqual(command(' '), Command.PASSIVE)
        self.assertEqual(command('1111'), Command.PASSIVE)  # held key
        self.assertEqual(command('q'), KeyboardCommands.QUIT)
        # Pasted text and escape sequences are not commands, whatever digits they contain.
        for chunk in ('go2', 'python scripts/run_mppi_go2.py', '\x1b[A', '\x1b[2~', '\x1b[1;2A', '\x1b', '', 'x'):
            self.assertIsNone(command(chunk), repr(chunk))


class FakeIO:
    """LowState of a robot standing still; records the written commands."""

    def __init__(self):
        self.q = STAND_POSE.copy()
        self.written = []
        self.now = 0.0
        self.alive = True
        self.remote = bytes(40)

    def latest(self):
        if not self.alive:
            return getattr(self, '_last', None)
        self._last = LowStateSample(
            received=self.now, tick=0, q=self.q.copy(), dq=np.zeros(12), tau=np.zeros(12),
            quat=np.array([1.0, 0, 0, 0]), gyro=np.zeros(3), acc=np.array([0, 0, 9.81]),
            foot_force=np.full(4, 50.0), remote=self.remote)
        return self._last

    def write(self, command):
        self.written.append(command)


class LowLevelLoopTests(unittest.TestCase):
    def setUp(self):
        ctx = mp.get_context('spawn')
        self.state, self.targets = SharedRecord(ctx, STATE_FIELDS), SharedRecord(ctx, TARGET_FIELDS)
        self.io = FakeIO()
        self.loop = LowLevelLoop(CONFIG, self.io, PACKAGE_ROOT / GO2.sim_path, self.state, self.targets)

    def run_for(self, seconds):
        for _ in range(round(seconds * CONFIG.control_rate)):
            self.io.now += 1.0 / CONFIG.control_rate
            command = self.loop.tick(self.io.now)
        return command

    def test_stand_mppi_and_stale_targets(self):
        command = self.run_for(0.05)
        assert self.loop.fsm.mode == Mode.PASSIVE and np.all(command.kp == 0)
        assert self.state.read()['mode'] == Mode.PASSIVE and self.state.read()['stamp'] > 0
        self.loop.fsm.request(Command.STAND)
        self.run_for(CONFIG.stand.blend_time * CONFIG.stand.ready_after + 0.05)
        self.loop.fsm.request(Command.MPPI)
        self.run_for(0.01)
        shared = self.state.read()
        assert shared['mode'] == Mode.MPPI and shared['session'] == 1
        assert np.allclose(shared['entry_q'], STAND_POSE) and 0.25 < shared['position'][2] < 0.35

        # Targets of this session drive the joints; then they stop and the loop goes passive.
        for k in range(20):
            self.targets.write(stamp=self.io.now, sequence=k + 1, session=1, q=STAND_POSE + 0.01)
            command = self.run_for(0.01)
        assert self.loop.fsm.mode == Mode.MPPI and np.all(command.kp == CONFIG.mppi_kp)
        command = self.run_for(CONFIG.guard.command_timeout + 0.02)
        assert self.loop.fsm.mode == Mode.PASSIVE and np.all(command.kp == 0)

    def test_remote_sticks_reach_the_mppi_process(self):
        self.io.remote = struct.pack('<2BH5f16x', 0, 0, 0, 0.5, -0.25, 0.0, 0.0, 1.0)  # lx, rx, ry, L2, ly
        self.run_for(0.01)
        assert np.allclose(self.state.read()['sticks'], [0.5, 1.0, -0.25])

    def test_r2_presses_are_counted_once_each(self):
        r2 = struct.pack('<2BH5f16x', 0, 0, 1 << 4, 0, 0, 0, 0, 0)  # keys bit 4: R2
        self.run_for(0.02)
        assert self.state.read()['target_resets'] == 0
        self.io.remote = r2
        self.run_for(0.1)  # held: one press
        assert self.state.read()['target_resets'] == 1
        self.io.remote = bytes(40)
        self.run_for(0.02)
        self.io.remote = r2
        self.run_for(0.02)
        assert self.state.read()['target_resets'] == 2

    def test_lowstate_loss_is_passive(self):
        self.loop.fsm.request(Command.STAND)
        self.run_for(0.1)
        assert self.loop.fsm.mode == Mode.STAND
        self.io.alive = False
        command = self.run_for(CONFIG.state_timeout + 0.01)
        assert self.loop.fsm.mode == Mode.PASSIVE and np.all(command.kp == 0)
        assert self.state.read()['stamp'] == 0.0


class FakeAgent:
    task = 'fake'

    def __init__(self):
        self.body_ref = np.zeros(13)
        self.goal_thresh = [0.1]
        self.goal_index = 0
        self.task_success = False
        self.restarts = []
        self.observations = []

    def restart_task(self, initial_action=None):
        self.restarts.append(np.asarray(initial_action).copy())

    def next_goal(self):
        pass

    def update(self, obs):
        self.observations.append(obs)
        return obs[7:19] + 0.01


class WorkerLoopTests(unittest.TestCase):
    def test_sessions_restart_the_task_in_a_new_frame(self):
        ctx = mp.get_context('spawn')
        state = SharedRecord(ctx, STATE_FIELDS)
        targets = SharedRecord(ctx, TARGET_FIELDS)
        status = SharedRecord(ctx, STATUS_FIELDS)
        stop = threading.Event()
        agent = FakeAgent()
        thread = threading.Thread(target=mppi_worker._loop, args=(agent, 100.0, -0.01, state, targets, status, stop))
        thread.start()
        try:
            entry = STAND_POSE + 0.05
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline:
                state.write(stamp=time.monotonic(), mode=float(Mode.MPPI), session=1.0, position=[3.0, -1.0, 0.3],
                            quat=yaw_quat(np.pi), q=STAND_POSE, entry_q=entry)
                time.sleep(0.005)
        finally:
            stop.set()
            thread.join(timeout=2)
        written = targets.read()
        assert len(agent.restarts) == 1 and np.allclose(agent.restarts[0], entry)
        assert written['session'] == 1 and written['sequence'] >= 10
        assert np.allclose(written['q'], STAND_POSE + 0.01)
        assert np.allclose(agent.observations[-1][:3], [0.0, 0.0, 0.29])  # The start pose is the origin.
        assert np.allclose(agent.observations[-1][3:7], [1, 0, 0, 0])
        assert status.read()['ready'] == 1.0 and status.read()['updates'] >= 10


class FakePoseAgent(FakeAgent):
    pose_tracking = True

    def __init__(self):
        super().__init__()
        self.goal_poses = []

    def set_goal_pose(self, x, y, yaw, velocity=(0.0, 0.0, 0.0)):
        self.goal_poses.append((x, y, yaw))


class WorkerTeleopTests(unittest.TestCase):
    def test_sticks_move_the_target_once_centred(self):
        ctx = mp.get_context('spawn')
        state = SharedRecord(ctx, STATE_FIELDS)
        targets = SharedRecord(ctx, TARGET_FIELDS)
        status = SharedRecord(ctx, STATUS_FIELDS)
        stop = threading.Event()
        agent = FakePoseAgent()
        thread = threading.Thread(target=mppi_worker._loop, args=(agent, 100.0, -0.01, state, targets, status,
                                                                  stop, CONFIG.teleop))
        thread.start()

        def hold(sticks, seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                state.write(stamp=time.monotonic(), mode=float(Mode.MPPI), session=1.0, position=[3.0, -1.0, 0.3],
                            quat=yaw_quat(np.pi), q=STAND_POSE, entry_q=STAND_POSE, sticks=sticks)
                time.sleep(0.005)

        try:
            hold([0.0, 1.0, 0.0], 0.2)  # held through the MPPI start: ignored
            held = np.array(agent.goal_poses)
            assert len(held) >= 5 and np.allclose(held, 0.0) and status.read()['sticks_armed'] == 0
            hold([0.0, 0.0, 0.0], 0.05)
            hold([0.0, 1.0, 0.0], 0.3)
        finally:
            stop.set()
            thread.join(timeout=2)
        x, y, yaw = agent.goal_poses[-1]
        assert status.read()['sticks_armed'] == 1
        # The robot does not move here, so the target stops at max_lead ahead of it (task frame +x).
        assert 0.05 < x <= CONFIG.teleop.max_lead + 1e-9 and abs(y) < 1e-9 and abs(yaw) < 1e-9
        # Task frame +x is odometry -x here (the robot faces yaw pi at (3, -1)).
        target = status.read()['target']
        assert np.allclose(target, [3.0 - x, -1.0, np.pi], atol=1e-6)


class WorkerR2Tests(unittest.TestCase):
    def test_r2_moves_the_target_to_the_robot(self):
        ctx = mp.get_context('spawn')
        state = SharedRecord(ctx, STATE_FIELDS)
        targets = SharedRecord(ctx, TARGET_FIELDS)
        status = SharedRecord(ctx, STATUS_FIELDS)
        stop = threading.Event()
        agent = FakePoseAgent()
        thread = threading.Thread(target=mppi_worker._loop, args=(agent, 100.0, -0.01, state, targets, status,
                                                                  stop, CONFIG.teleop))
        thread.start()

        def hold(sticks, resets, seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                state.write(stamp=time.monotonic(), mode=float(Mode.MPPI), session=1.0, position=[1.0, 2.0, 0.3],
                            quat=yaw_quat(0.0), q=STAND_POSE, entry_q=STAND_POSE, sticks=sticks,
                            target_resets=resets)
                time.sleep(0.005)

        try:
            hold([0.0, 0.0, 0.0], 3, 0.05)  # presses before the MPPI start do not count
            assert np.allclose(agent.goal_poses[-1], 0.0)
            hold([0.0, 1.0, -1.0], 3, 0.3)  # forward and turning: the target leads the robot
            led = np.array(agent.goal_poses[-1])
            assert led[0] > 0.05 and led[2] > 0.05
            hold([0.0, 1.0, -1.0], 4, 0.2)  # R2 while the sticks are still pushed
            assert np.allclose(agent.goal_poses[-1], 0.0, atol=1e-9)  # the robot's pose (task frame origin)
            assert status.read()['sticks_armed'] == 0
            hold([0.0, 0.0, 0.0], 4, 0.05)
            hold([0.0, 1.0, 0.0], 4, 0.2)
        finally:
            stop.set()
            thread.join(timeout=2)
        assert agent.goal_poses[-1][0] > 0.05 and status.read()['sticks_armed'] == 1


class LowCmdTests(unittest.TestCase):
    def test_motor_order_mode_and_crc(self):
        try:
            from whole_body_mppi.hardware import unitree_io
            sdk = unitree_io.import_sdk()
        except ImportError:
            self.skipTest('unitree_sdk2py not installed')
        from whole_body_mppi.hardware.fsm import MotorCommand
        cmd = unitree_io.new_lowcmd(sdk)
        command = MotorCommand.hold(np.arange(12) * 0.1, 80.0, 3.5)
        unitree_io.fill_lowcmd(cmd, command)
        cmd.crc = sdk['CRC']().Crc(cmd)
        assert JOINT_NAMES[0] == 'FR_hip_joint' and cmd.motor_cmd[0].q == 0.0
        assert np.isclose(cmd.motor_cmd[11].q, 1.1) and cmd.motor_cmd[11].kp == 80.0
        assert all(cmd.motor_cmd[i].mode == unitree_io.MOTOR_MODE_SERVO for i in range(20))
        assert (cmd.head[0], cmd.head[1], cmd.level_flag) == (0xFE, 0xEF, 0xFF) and cmd.crc != 0


if __name__ == '__main__':
    unittest.main()
