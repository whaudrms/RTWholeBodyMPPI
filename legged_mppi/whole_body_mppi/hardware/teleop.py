"""Unitree remote sticks -> MPPI target pose (x, y, yaw) for the teleop task.

The sticks move the target, MPPI walks the robot to it:
    left stick  ly: forward/back,  lx: right/left    (in the target's heading frame)
    right stick rx: yaw, right = clockwise
the same mapping as the OCS2 Go2 stack (TargetManager: ly, -lx, -rx).

The target moves at the commanded velocity and is kept within max_lead [m] and
max_yaw_lead [rad] of the robot, so the robot's speed follows the stick and the target can
never run away from it. Released sticks leave the target where it is: the robot walks onto it
and stops. R2 moves the target to where the robot is now (the MPPI process calls reset).
After each reset (every MPPI engagement, every R2) the sticks count only once all of them
have been centred, so a stick held while starting MPPI or pressing R2 does not move the robot.
"""
import struct

import numpy as np


def remote_sticks(wireless_remote):
    """(lx, ly, rx) from the 40-byte LowState.wireless_remote; non-finite values read as 0.

    Layout (xRockerBtnDataStruct, little endian): head[2], keys uint16, lx, rx, ry, L2, ly floats.
    """
    lx, rx, _ry, _l2, ly = struct.unpack_from('<5f', bytes(wireless_remote), 4)
    sticks = np.array([lx, ly, rx], dtype=float)
    sticks[~np.isfinite(sticks)] = 0.0
    return sticks


def apply_deadzone(value, deadzone):
    """0 within the deadzone, then linear to +-1 at full tilt (as go2_ws RcMapper)."""
    magnitude = abs(float(value))
    if not np.isfinite(magnitude) or magnitude <= deadzone:
        return 0.0
    return float(np.copysign(min((magnitude - deadzone) / (1.0 - deadzone), 1.0), value))


def wrap_angle(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class StickTeleop:
    def __init__(self, config):
        """config: config.TeleopConfig."""
        self.config = config
        self.target = np.zeros(3)     # x, y, yaw (yaw not wrapped, so it can turn past +-pi)
        self.velocity = np.zeros(3)   # commanded vx, vy [m/s] in the target heading frame, yaw rate [rad/s]
        self.armed = False

    def reset(self, x, y, yaw):
        """Hold the given pose; the sticks are ignored until they have been centred."""
        self.target = np.array([x, y, yaw], dtype=float)
        self.velocity = np.zeros(3)
        self.armed = False

    def step(self, dt, sticks, base_xy, base_yaw):
        """Advance the target by dt [s] with sticks (lx, ly, rx); returns the target (x, y, yaw)."""
        cfg = self.config
        lx, ly, rx = (apply_deadzone(v, cfg.deadzone) for v in sticks)
        if not self.armed:
            self.armed = lx == 0.0 and ly == 0.0 and rx == 0.0
            lx = ly = rx = 0.0
        self.velocity = np.array([ly * cfg.max_speed_x, -lx * cfg.max_speed_y, -rx * cfg.max_yaw_rate])
        dt = float(np.clip(dt, 0.0, 0.1))

        yaw = self.target[2]
        c, s = np.cos(yaw), np.sin(yaw)
        self.target[0] += (c * self.velocity[0] - s * self.velocity[1]) * dt
        self.target[1] += (s * self.velocity[0] + c * self.velocity[1]) * dt
        self.target[2] += self.velocity[2] * dt

        base_xy = np.asarray(base_xy, dtype=float)
        offset = self.target[:2] - base_xy
        distance = float(np.linalg.norm(offset))
        if distance > cfg.max_lead:
            self.target[:2] = base_xy + offset * (cfg.max_lead / distance)
        yaw_error = wrap_angle(self.target[2] - base_yaw)
        if abs(yaw_error) > cfg.max_yaw_lead:
            # Keep the target yaw continuous: move it back by the excess only.
            self.target[2] -= yaw_error - np.copysign(cfg.max_yaw_lead, yaw_error)
        return self.target.copy()
