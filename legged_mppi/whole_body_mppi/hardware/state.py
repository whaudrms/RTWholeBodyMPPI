"""Estimated robot state -> the 37-dim MPPI observation in the task frame.

The hardware tasks give goals relative to where the robot starts (goal 0 is the origin,
heading +x), so each MPPI engagement fixes a task frame at the current base pose: its
origin is the base xy, its x axis the base heading. Heights are the estimated height above
the ground plus height_offset, the rest height of the MPPI rollout model (see go2_hardware.yml).

Observation (MuJoCo qpos + qvel): position 3, quaternion wxyz 4, joints 12,
linear velocity in world axes 3, angular velocity in body axes 3, joint velocities 12.
"""
import numpy as np


def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw])


def yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class TaskFrame:
    def __init__(self, origin_xy, yaw, height_offset):
        self.origin = np.array([origin_xy[0], origin_xy[1], 0.0], dtype=float)
        self.yaw = float(yaw)
        self.height_offset = float(height_offset)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self._to_task = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        self._yaw_inverse = np.array([np.cos(self.yaw / 2), 0.0, 0.0, -np.sin(self.yaw / 2)])

    @classmethod
    def at_pose(cls, position, quat_wxyz, height_offset):
        return cls(position[:2], yaw_of(quat_wxyz), height_offset)

    def position(self, p):
        task = self._to_task @ (np.asarray(p, dtype=float) - self.origin)
        task[2] += self.height_offset
        return task

    def orientation(self, quat_wxyz):
        q = quat_multiply(self._yaw_inverse, np.asarray(quat_wxyz, dtype=float))
        return q / np.linalg.norm(q)

    def vector(self, v):
        return self._to_task @ np.asarray(v, dtype=float)

    def planar_pose_to_odometry(self, x, y, yaw):
        """Inverse of the planar part: a task-frame pose (x, y, yaw) in the odometry frame."""
        xy = self.origin[:2] + self._to_task[:2, :2].T @ np.array([x, y], dtype=float)
        return np.array([xy[0], xy[1], self.yaw + yaw])


def observation(frame, position, quat_wxyz, velocity_world, gyro_body, q, dq):
    """37-dim MPPI observation; joints in actuator order FR, FL, RR, RL."""
    obs = np.concatenate((frame.position(position), frame.orientation(quat_wxyz), np.asarray(q, dtype=float),
                          frame.vector(velocity_world), np.asarray(gyro_body, dtype=float),
                          np.asarray(dq, dtype=float)))
    if obs.shape != (37,):
        raise ValueError(f'observation has shape {obs.shape}, expected (37,)')
    return obs
