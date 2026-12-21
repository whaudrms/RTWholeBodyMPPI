"""Operator state machine of the Go2 runtime: passive, stand and MPPI.

Commands use the keyboard numbers of the OCS2 Go2 stack, so the operating procedure
is the same: 2 stands up, 4 starts the controller (here MPPI), 1 is passive.
    passive --2--> stand --4 (stand-up done)--> mppi
    any --1--> passive;  mppi --2--> stand
    MPPI guard faults -> passive or stand; LowState stale -> passive
"""
import logging
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from whole_body_mppi.hardware.safety import PASSIVE, TargetGuard

LOG = logging.getLogger('go2_hw')


class Mode(IntEnum):
    PASSIVE = 0
    STAND = 1
    MPPI = 2


class Command(IntEnum):
    NONE = 0
    PASSIVE = 1
    STAND = 2
    MPPI = 4


@dataclass
class MotorCommand:
    """One LowCmd worth of joint commands, actuator order FR, FL, RR, RL."""
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray

    @classmethod
    def damping(cls, kd, n=12):
        """kp 0, no torque: each joint only resists its own speed."""
        zeros = np.zeros(n)
        return cls(zeros.copy(), zeros.copy(), zeros.copy(), np.full(n, float(kd)), zeros.copy())

    @classmethod
    def hold(cls, q, kp, kd):
        q = np.asarray(q, dtype=float).copy()
        n = len(q)
        return cls(q, np.zeros(n), np.full(n, float(kp)), np.full(n, float(kd)), np.zeros(n))


# Unitree wireless remote: bit order of the 16-bit key field (LowState wireless_remote[2..3]).
KEY_R1, KEY_L1, KEY_START, KEY_SELECT = 1 << 0, 1 << 1, 1 << 2, 1 << 3
KEY_R2, KEY_L2, KEY_F1, KEY_F2 = 1 << 4, 1 << 5, 1 << 6, 1 << 7
KEY_A, KEY_B, KEY_X, KEY_Y = 1 << 8, 1 << 9, 1 << 10, 1 << 11


def remote_keys(wireless_remote):
    """Key bits from the 40-byte LowState.wireless_remote (little endian uint16 at byte 2)."""
    return int(wireless_remote[2]) | (int(wireless_remote[3]) << 8)


class RemoteCommands:
    """Remote buttons -> commands, with the combinations of the OCS2 stack.

    SELECT or B: passive, while held (also with other buttons). L2+A: stand.
    L2+Y: MPPI. Stand and MPPI fire once per press.
    """

    def __init__(self):
        self._previous = Command.NONE

    def update(self, keys):
        if keys & (KEY_SELECT | KEY_B):
            self._previous = Command.PASSIVE
            return Command.PASSIVE
        held = lambda mask: (keys & mask) == mask
        combo = Command.NONE
        if held(KEY_L2 | KEY_A):
            combo = Command.STAND
        elif held(KEY_L2 | KEY_Y):
            combo = Command.MPPI
        fired = combo if combo != self._previous else Command.NONE
        self._previous = combo
        return fired


class Go2Fsm:
    def __init__(self, config):
        """config: HardwareConfig."""
        self.config = config
        self.guard = TargetGuard(config.guard, config.joint_lower, config.joint_upper)
        self.mode = Mode.PASSIVE
        self.session = 0              # increases with every MPPI entry
        self.entry_q = np.zeros(12)   # measured joint positions at the last MPPI entry
        self.last_fault = None
        self._pending = Command.NONE
        self._last_now = None
        self._stand_progress = 0.0
        self._stand_start = None

    def request(self, command):
        """Queue an operator command for the next step; passive is never overwritten."""
        command = Command(command)
        if command != Command.NONE and self._pending != Command.PASSIVE:
            self._pending = command

    @property
    def stand_ready(self):
        return self.mode == Mode.STAND and self._stand_progress >= self.config.stand.ready_after

    def _switch(self, mode, now, measured, reason, last_sequence=0):
        LOG.info('%s -> %s (%s)', self.mode.name.lower(), mode.name.lower(), reason)
        self.mode = mode
        if mode == Mode.STAND:
            self._stand_start = np.asarray(measured, dtype=float).copy()
            self._stand_progress = 0.0
        elif mode == Mode.MPPI:
            self.session += 1
            self.entry_q = np.asarray(measured, dtype=float).copy()
            self.guard.enter(now, measured, self.session, last_sequence)

    def step(self, now, sample, state_fresh, target=None, last_sequence=0):
        """Return the MotorCommand for this tick.

        sample: newest LowStateSample (may be None before the first one); state_fresh: it is
        recent enough to act on; target: newest MPPI Target; last_sequence: newest target
        sequence, so a new MPPI session ignores what was written before it.
        """
        dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
        self._last_now = now
        command, self._pending = self._pending, Command.NONE
        cfg = self.config

        if not state_fresh or sample is None:
            if self.mode != Mode.PASSIVE:
                self._switch(Mode.PASSIVE, now, None, 'LowState stale')
            return MotorCommand.damping(cfg.passive_kd)

        measured = sample.q
        if command == Command.PASSIVE and self.mode != Mode.PASSIVE:
            self._switch(Mode.PASSIVE, now, measured, 'operator')
        elif self.mode == Mode.PASSIVE and command == Command.STAND:
            self._switch(Mode.STAND, now, measured, 'operator')
        elif self.mode == Mode.STAND and command == Command.MPPI:
            if self.stand_ready:
                self._switch(Mode.MPPI, now, measured, 'operator', last_sequence)
            else:
                LOG.warning('MPPI refused: the stand-up has not finished')
        elif self.mode == Mode.MPPI and command == Command.STAND:
            self._switch(Mode.STAND, now, measured, 'operator')

        if self.mode == Mode.MPPI:
            q_des, fault = self.guard.step(now, measured, sample.quat, target)
            if fault is None:
                return MotorCommand.hold(q_des, cfg.mppi_kp, cfg.mppi_kd)
            self.last_fault = fault
            LOG.warning('MPPI fault: %s', fault.reason)
            self._switch(Mode.PASSIVE if fault.next_state == PASSIVE else Mode.STAND, now, measured,
                         fault.reason)
            dt = 0.0  # The stand blend starts from the measured pose this tick.

        if self.mode == Mode.STAND:
            stand = cfg.stand
            self._stand_progress += dt / stand.blend_time
            phase = np.tanh(self._stand_progress)
            q = phase * np.asarray(stand.pose) + (1.0 - phase) * self._stand_start
            return MotorCommand.hold(q, stand.kp, stand.kd)
        return MotorCommand.damping(cfg.passive_kd)
