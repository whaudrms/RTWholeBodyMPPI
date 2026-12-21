"""Go2 runtime: MPPI target guard, operator state machine and remote mapping (no DDS)."""
import unittest
from types import SimpleNamespace

import numpy as np

from whole_body_mppi.hardware.config import load_config
from whole_body_mppi.hardware.fsm import (KEY_A, KEY_B, KEY_L2, KEY_SELECT, KEY_Y, Command, Go2Fsm, Mode,
                                          RemoteCommands, remote_keys)
from whole_body_mppi.hardware.safety import PASSIVE, STAND, Target, TargetGuard, tilt_angle

CONFIG = load_config()
STAND_POSE = np.asarray(CONFIG.stand.pose)
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])
DT = 1.0 / CONFIG.control_rate


def sample(q=STAND_POSE, quat=UPRIGHT):
    return SimpleNamespace(q=np.asarray(q, dtype=float), quat=np.asarray(quat, dtype=float))


def roll(angle):
    return np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = TargetGuard(CONFIG.guard, CONFIG.joint_lower, CONFIG.joint_upper)
        self.guard.enter(10.0, STAND_POSE, session=1, last_sequence=5)

    def target(self, offset, stamp, sequence, session=1):
        return Target(STAND_POSE + offset, stamp, sequence, session)

    def test_holds_entry_pose_and_ignores_old_or_foreign_targets(self):
        q, fault = self.guard.step(10.01, STAND_POSE, UPRIGHT, self.target(0.05, 9.0, 5))
        assert fault is None and np.allclose(q, STAND_POSE)
        q, fault = self.guard.step(10.02, STAND_POSE, UPRIGHT, self.target(0.05, 10.02, 9, session=0))
        assert fault is None and np.allclose(q, STAND_POSE) and not self.guard.started

    def test_ramp_then_tracking(self):
        ramp = CONFIG.guard.entry_ramp_time
        offset = np.linspace(-0.1, 0.1, 12)
        q, _ = self.guard.step(10.0, STAND_POSE, UPRIGHT, self.target(offset, 10.0, 6))
        assert np.allclose(q, STAND_POSE)  # Ramp starts at zero.
        q, _ = self.guard.step(10.0 + ramp / 2, STAND_POSE, UPRIGHT, self.target(offset, 10.0 + ramp / 2, 7))
        assert np.allclose(q, STAND_POSE + 0.5 * offset)
        q, _ = self.guard.step(10.0 + ramp + 0.01, STAND_POSE, UPRIGHT, self.target(offset, 10.0 + ramp, 8))
        assert np.allclose(q, STAND_POSE + offset)

    def test_targets_are_clamped_to_the_joint_limits(self):
        near = STAND_POSE.copy()
        near[2] = -0.9  # FR calf close to its upper limit -0.83776
        self.guard.enter(10.0, near, session=1, last_sequence=5)
        beyond = near.copy()
        beyond[2] = -0.5
        self.guard.step(10.0, near, UPRIGHT, Target(beyond, 10.0, 6, 1))
        q, fault = self.guard.step(20.0, near, UPRIGHT, Target(beyond, 20.0, 7, 1))
        assert fault is None and np.isclose(q[2], CONFIG.joint_upper[2])

    def test_non_finite_targets_are_rejected_then_stale(self):
        bad = STAND_POSE.copy()
        bad[4] = np.nan
        self.guard.step(10.0, STAND_POSE, UPRIGHT, self.target(0.0, 10.0, 6))
        q, fault = self.guard.step(10.01, STAND_POSE, UPRIGHT, Target(bad, 10.01, 7, 1))
        assert fault is None and self.guard.rejected == 1 and np.isfinite(q).all()
        _, fault = self.guard.step(10.0 + CONFIG.guard.command_timeout + 0.01, STAND_POSE, UPRIGHT, None)
        assert fault.next_state == PASSIVE and 'stale' in fault.reason

    def test_first_target_timeout_returns_to_stand(self):
        _, fault = self.guard.step(10.0 + CONFIG.guard.first_command_timeout + 0.01, STAND_POSE, UPRIGHT, None)
        assert fault.next_state == STAND

    def test_far_first_target_returns_to_stand(self):
        _, fault = self.guard.step(10.0, STAND_POSE, UPRIGHT,
                                   self.target(CONFIG.guard.max_entry_error + 0.05, 10.0, 6))
        assert fault.next_state == STAND and 'first target' in fault.reason

    def test_target_jump_is_passive(self):
        self.guard.step(10.0, STAND_POSE, UPRIGHT, self.target(0.0, 10.0, 6))
        _, fault = self.guard.step(10.01, STAND_POSE, UPRIGHT,
                                   self.target(CONFIG.guard.max_target_step + 0.05, 10.01, 7))
        assert fault.next_state == PASSIVE and 'jump' in fault.reason

    def test_tilt_is_passive(self):
        assert np.isclose(tilt_angle(roll(np.pi / 3)), np.pi / 3)
        _, fault = self.guard.step(10.0, STAND_POSE, roll(np.pi / 3), self.target(0.0, 10.0, 6))
        assert fault.next_state == PASSIVE and 'tilt' in fault.reason


class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.fsm = Go2Fsm(CONFIG)
        self.now = 0.0

    def step(self, seconds=DT, q=STAND_POSE, quat=UPRIGHT, fresh=True, target=None, last_sequence=0):
        command = None
        for _ in range(max(1, round(seconds / DT))):
            self.now += DT
            command = self.fsm.step(self.now, sample(q, quat), fresh, target, last_sequence)
        return command

    def stand_up(self):
        self.fsm.request(Command.STAND)
        self.step(CONFIG.stand.blend_time * CONFIG.stand.ready_after + 0.05)
        assert self.fsm.stand_ready

    def test_passive_is_pure_damping(self):
        command = self.step()
        assert self.fsm.mode == Mode.PASSIVE
        assert np.all(command.kp == 0) and np.all(command.kd == CONFIG.passive_kd) and np.all(command.tau == 0)

    def test_stand_up_blend_and_mppi_entry(self):
        lying = np.array([0.0, 1.2, -2.7] * 4)
        self.fsm.request(Command.STAND)
        command = self.step(q=lying)
        assert self.fsm.mode == Mode.STAND and np.all(command.kp == CONFIG.stand.kp)
        assert np.allclose(command.q, lying, atol=0.01)  # The blend starts at the measured pose.
        self.fsm.request(Command.MPPI)
        self.step(0.2, q=lying)
        assert self.fsm.mode == Mode.STAND  # Refused before the stand-up finished.
        command = self.step(CONFIG.stand.blend_time * CONFIG.stand.ready_after, q=lying)
        assert np.allclose(command.q, STAND_POSE, atol=0.15)
        self.fsm.request(Command.MPPI)
        command = self.step(last_sequence=7)
        assert self.fsm.mode == Mode.MPPI and self.fsm.session == 1
        assert np.all(command.kp == CONFIG.mppi_kp) and np.allclose(command.q, STAND_POSE)
        assert self.fsm.guard.last_sequence == 7

    def test_mppi_targets_and_operator_exits(self):
        self.stand_up()
        self.fsm.request(Command.MPPI)
        self.step(last_sequence=3)
        target = Target(STAND_POSE + 0.02, self.now, 4, self.fsm.session)
        command = self.step(target=target, last_sequence=4)
        assert self.fsm.mode == Mode.MPPI and np.all(command.kd == CONFIG.mppi_kd)
        self.fsm.request(Command.STAND)
        self.step()
        assert self.fsm.mode == Mode.STAND
        self.fsm.request(Command.PASSIVE)
        self.step()
        assert self.fsm.mode == Mode.PASSIVE

    def test_stale_targets_and_stale_state_go_passive(self):
        self.stand_up()
        self.fsm.request(Command.MPPI)
        self.step()
        self.step(target=Target(STAND_POSE, self.now, 1, self.fsm.session), last_sequence=1)
        command = self.step(CONFIG.guard.command_timeout + 0.02)
        assert self.fsm.mode == Mode.PASSIVE and np.all(command.kp == 0)
        assert 'stale' in self.fsm.last_fault.reason
        self.stand_up()
        command = self.step(fresh=False)
        assert self.fsm.mode == Mode.PASSIVE and np.all(command.kp == 0)

    def test_far_first_target_returns_to_stand_blend(self):
        self.stand_up()
        self.fsm.request(Command.MPPI)
        self.step()
        far = Target(STAND_POSE + CONFIG.guard.max_entry_error + 0.1, self.now, 1, self.fsm.session)
        command = self.step(target=far, last_sequence=1)
        assert self.fsm.mode == Mode.STAND and np.all(command.kp == CONFIG.stand.kp)
        assert np.allclose(command.q, STAND_POSE, atol=1e-6)

    def test_passive_request_is_not_overwritten(self):
        self.stand_up()
        self.fsm.request(Command.PASSIVE)
        self.fsm.request(Command.MPPI)
        self.step()
        assert self.fsm.mode == Mode.PASSIVE


class RemoteTests(unittest.TestCase):
    def test_key_field_and_combinations(self):
        frame = bytearray(40)
        frame[2:4] = (KEY_L2 | KEY_A).to_bytes(2, 'little')
        assert remote_keys(frame) == KEY_L2 | KEY_A
        remote = RemoteCommands()
        assert remote.update(KEY_L2 | KEY_A) == Command.STAND
        assert remote.update(KEY_L2 | KEY_A) == Command.NONE  # Once per press.
        assert remote.update(0) == Command.NONE
        assert remote.update(KEY_L2 | KEY_Y) == Command.MPPI
        assert remote.update(KEY_A) == Command.NONE
        for keys in (KEY_SELECT, KEY_B, KEY_L2 | KEY_B, KEY_L2 | KEY_Y | KEY_SELECT):
            assert remote.update(keys) == Command.PASSIVE
            assert remote.update(keys) == Command.PASSIVE  # Passive while held.


if __name__ == '__main__':
    unittest.main()
