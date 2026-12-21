"""Fixed-layout records shared between the 500 Hz loop and the MPPI process.

Each record is one locked multiprocessing array of doubles with named fields; reads and
writes copy whole records, so a reader never sees half of an update.
"""
import numpy as np

# Low-level loop -> MPPI process.
STATE_FIELDS = {
    'stamp': 1,      # time.monotonic() of the LowState the estimate used; 0 = none yet
    'mode': 1,       # fsm.Mode
    'session': 1,    # MPPI engagement counter
    'position': 3,   # estimated base position (odometry frame)
    'quat': 4,       # IMU orientation, wxyz
    'velocity': 3,   # estimated base velocity, world axes
    'gyro': 3,       # body angular velocity
    'q': 12,         # joint positions, actuator order
    'dq': 12,
    'entry_q': 12,   # joint positions at the MPPI entry of this session
    'sticks': 3,     # remote lx, ly, rx as received (teleop task)
    'target_resets': 1,  # R2 presses so far (teleop task: target to the robot's pose)
}
# MPPI process -> low-level loop.
TARGET_FIELDS = {
    'stamp': 1,      # time.monotonic() when written
    'sequence': 1,
    'session': 1,
    'q': 12,
}
# MPPI process -> runner (status line, shutdown).
STATUS_FIELDS = {
    'ready': 1,         # the controller is built and waiting for an engagement
    'failed': 1,        # the process stopped on an exception
    'update_ms': 1,     # duration of the last MPPI update
    'updates': 1,
    'overruns': 1,      # updates that did not fit in the MPPI period
    'goal_index': 1,
    'task_success': 1,
    'target': 3,        # teleop target x, y, yaw in the odometry frame
    'sticks_armed': 1,  # teleop: the sticks have been centred since the MPPI start
}


class SharedRecord:
    def __init__(self, ctx, layout):
        """ctx: a multiprocessing context; layout: {field: size}."""
        self.layout = dict(layout)
        self._slices, start = {}, 0
        for name, size in self.layout.items():
            self._slices[name] = slice(start, start + size)
            start += size
        self._array = ctx.Array('d', start)

    def write(self, **values):
        unknown = set(values) - set(self.layout)
        if unknown:
            raise KeyError(f'unknown fields {sorted(unknown)}')
        with self._array.get_lock():
            buffer = np.frombuffer(self._array.get_obj())
            for name, value in values.items():
                buffer[self._slices[name]] = value

    def read(self):
        """All fields; size-1 fields as floats, the others as arrays."""
        with self._array.get_lock():
            buffer = np.frombuffer(self._array.get_obj()).copy()
        return {name: (float(buffer[s.start]) if s.stop - s.start == 1 else buffer[s])
                for name, s in self._slices.items()}
