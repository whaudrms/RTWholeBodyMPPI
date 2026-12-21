"""Checks between the MPPI process and the motors (port of the StateMPPI controller state).

The guard runs in the 500 Hz loop. It holds the entry pose until the first target,
ramps into the targets, and reports a fault instead of passing on a target that is
stale, jumps, is far from the measured pose at entry, or arrives while the base tips over.
"""
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

PASSIVE = 'passive'
STAND = 'stand'


@dataclass(frozen=True)
class Target:
    position: np.ndarray  # 12 joint targets, actuator order
    stamp: float          # time.monotonic() when the MPPI process wrote it
    sequence: int         # increases with every target the MPPI process writes
    session: int          # MPPI engagement the target was computed for


class GuardFault(NamedTuple):
    reason: str
    next_state: str       # PASSIVE or STAND


def tilt_angle(quat_wxyz):
    """Angle between the base z axis and world z [rad]."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm2 = w * w + x * x + y * y + z * z
    if not norm2 > 1e-6:
        return 0.0
    return float(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y) / norm2, -1.0, 1.0)))


class TargetGuard:
    def __init__(self, config, lower, upper):
        """config: GuardConfig; lower/upper: joint limits the targets are clamped to."""
        self.config = config
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        if self.lower.shape != self.upper.shape or np.any(self.lower > self.upper):
            raise ValueError('joint limits must have equal shapes and lower <= upper')
        self.rejected = 0
        self.fault = None
        self.started = False

    def enter(self, now, measured, session, last_sequence):
        """Start holding the measured pose; only targets of this session after last_sequence count."""
        measured = np.asarray(measured, dtype=float)
        if measured.shape != self.lower.shape or not np.isfinite(measured).all():
            raise ValueError('measured joint positions must be finite and one per joint')
        self.latched = measured.copy()
        self.target = measured.copy()
        self.entry_time = now
        self.session = session
        self.last_sequence = last_sequence
        self.last_stamp = None
        self.started = False
        self.ramp_start = None
        self.fault = None

    def accept(self, target: Optional[Target]):
        """The clamped target if it is new for this session and valid, else None."""
        if target is None or target.session != self.session or target.sequence <= self.last_sequence:
            return None
        position = np.asarray(target.position, dtype=float)
        if position.shape != self.lower.shape or not np.isfinite(position).all():
            self.rejected += 1
            self.last_sequence = target.sequence  # Count it once; staleness ends the session.
            return None
        return np.clip(position, self.lower, self.upper)

    def _fail(self, reason, next_state):
        self.fault = GuardFault(reason, next_state)
        return None, self.fault

    def step(self, now, measured, quat_wxyz, target: Optional[Target]):
        """Return (joint position command, None) or (None, GuardFault)."""
        if self.fault is not None:
            return None, self.fault
        cfg = self.config
        if tilt_angle(quat_wxyz) > cfg.max_tilt:
            return self._fail('base tilt above mppi.max_tilt', PASSIVE)

        position = self.accept(target)
        if position is not None:
            if not self.started:
                if np.max(np.abs(position - np.asarray(measured))) > cfg.max_entry_error:
                    return self._fail('first target too far from the measured pose (mppi.max_entry_error)', STAND)
                self.started = True
                self.ramp_start = now
            elif np.max(np.abs(position - self.target)) > cfg.max_target_step:
                return self._fail('target jump above mppi.max_target_step', PASSIVE)
            self.target = position
            self.last_sequence = target.sequence
            self.last_stamp = target.stamp

        if not self.started:
            if now - self.entry_time > cfg.first_command_timeout:
                return self._fail('no target within mppi.first_command_timeout', STAND)
            return self.latched.copy(), None
        if now - self.last_stamp > cfg.command_timeout:
            return self._fail('targets stale (mppi.command_timeout)', PASSIVE)

        alpha = 1.0 if cfg.entry_ramp_time <= 0 else min(1.0, (now - self.ramp_start) / cfg.entry_ramp_time)
        return self.latched + alpha * (self.target - self.latched), None
