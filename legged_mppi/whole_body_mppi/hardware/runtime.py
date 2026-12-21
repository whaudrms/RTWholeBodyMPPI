"""The 500 Hz loop: LowState -> estimator -> state machine -> LowCmd, plus operator input and logs."""
import logging
import os
import queue
import select
import sys
import threading
import time
from pathlib import Path

import numpy as np

from whole_body_mppi.hardware.estimator import LegKinematics, LinearKalmanFilter
from whole_body_mppi.hardware.fsm import KEY_R2, Command, Go2Fsm, Mode, RemoteCommands, remote_keys
from whole_body_mppi.hardware.safety import Target
from whole_body_mppi.hardware.teleop import remote_sticks

LOG = logging.getLogger('go2_hw')


class LowLevelLoop:
    def __init__(self, config, io, model_path, state, targets):
        """io: UnitreeLowLevelIO (or a test double with latest() and write()); state/targets: SharedRecords."""
        self.config = config
        self.io = io
        self.state = state
        self.targets = targets
        self.fsm = Go2Fsm(config)
        self.estimator = LinearKalmanFilter(config.estimator, LegKinematics(model_path))
        self.remote = RemoteCommands()
        self.estimate = None
        self.sample = None
        self.state_fresh = False
        self._last_received = None
        self.target_resets = 0  # R2 presses (rising edges); the MPPI process acts on each new one
        self._r2_held = False

    def tick(self, now):
        """One control period; returns the MotorCommand that was written."""
        cfg = self.config
        sample = self.io.latest()
        if sample is not None and sample.received != self._last_received:
            dt = (1.0 / cfg.control_rate if self._last_received is None
                  else sample.received - self._last_received)
            self._last_received = sample.received
            self.estimate = self.estimator.update(dt, sample.quat, sample.gyro, sample.acc,
                                                  sample.q, sample.dq, sample.foot_force)
            keys = remote_keys(sample.remote)
            self.fsm.request(self.remote.update(keys))
            r2 = bool(keys & KEY_R2)
            if r2 and not self._r2_held:
                self.target_resets += 1
            self._r2_held = r2
        self.sample = sample
        self.state_fresh = (sample is not None and self.estimate is not None
                            and now - sample.received <= cfg.state_timeout)

        written = self.targets.read()
        last_sequence = int(written['sequence'])
        target = None
        if last_sequence > 0:
            target = Target(written['q'], written['stamp'], last_sequence, int(written['session']))
        command = self.fsm.step(now, sample, self.state_fresh, target, last_sequence)
        self.io.write(command)

        if self.state_fresh:
            self.state.write(stamp=sample.received, mode=float(self.fsm.mode), session=float(self.fsm.session),
                             position=self.estimate.position, quat=sample.quat, velocity=self.estimate.velocity,
                             gyro=sample.gyro, q=sample.q, dq=sample.dq, entry_q=self.fsm.entry_q,
                             sticks=remote_sticks(sample.remote), target_resets=float(self.target_resets))
        else:
            self.state.write(stamp=0.0, mode=float(self.fsm.mode), session=float(self.fsm.session))
        return command


class KeyboardCommands:
    """Single keys from the terminal: 1/space passive, 2 stand, 4 MPPI, q quit.

    The terminal is in cbreak mode (no echo) while the runner owns it; stop() restores it.
    """
    KEYS = {'1': Command.PASSIVE, ' ': Command.PASSIVE, '2': Command.STAND, '4': Command.MPPI}
    QUIT = 'quit'

    @classmethod
    def command_for(cls, chunk):
        """Command for the bytes one read returned, or None.

        A key press arrives alone (or repeated, when held). Pasted text and escape sequences
        (arrows: ESC [ A, Insert: ESC [ 2 ~) arrive as one mixed chunk and are ignored, so a
        pasted 'go2' or an Insert key cannot start the stand-up.
        """
        if not chunk or len(set(chunk)) != 1:
            return None
        key = chunk[0]
        if key in ('q', 'Q'):
            return cls.QUIT
        return cls.KEYS.get(key)

    def __init__(self):
        self.commands = queue.Queue()
        self.quit = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._saved = None

    def start(self):
        if not sys.stdin.isatty():
            LOG.warning('stdin is not a terminal: keyboard commands are off (the remote still works)')
            return self
        import termios
        import tty
        self._saved = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        self._thread = threading.Thread(target=self._run, name='keyboard', daemon=True)
        self._thread.start()
        return self

    def _run(self):
        fd = sys.stdin.fileno()
        while not self._stop.is_set():
            readable, _, _ = select.select([fd], [], [], 0.1)
            if not readable:
                continue
            # os.read returns everything pending at once (sys.stdin.read(1) would split a paste).
            command = self.command_for(os.read(fd, 1024).decode(errors='replace'))
            if command == self.QUIT:
                self.commands.put(Command.PASSIVE)
                self.quit.set()
            elif command is not None:
                self.commands.put(command)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._saved is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._saved)
            self._saved = None


class Recorder:
    """Decimated run log (default 100 Hz) saved as one .npz file."""
    FIELDS = ('time', 'mode', 'session', 'q', 'dq', 'tau', 'q_cmd', 'kp', 'kd', 'position', 'velocity',
              'quat', 'gyro', 'acc', 'foot_force', 'contact', 'sticks', 'target_sequence', 'tick_ms')

    def __init__(self, path, every):
        self.path = Path(path)
        self.every = max(1, int(every))
        self.rows = {name: [] for name in self.FIELDS}
        self._count = 0

    def add(self, now, loop, command, target_sequence, tick_ms):
        self._count += 1
        sample, estimate = loop.sample, loop.estimate
        if self._count % self.every or sample is None or estimate is None:
            return
        values = dict(time=now, mode=int(loop.fsm.mode), session=loop.fsm.session, q=sample.q, dq=sample.dq,
                      tau=sample.tau, q_cmd=command.q, kp=command.kp, kd=command.kd, position=estimate.position,
                      velocity=estimate.velocity, quat=sample.quat, gyro=sample.gyro, acc=sample.acc,
                      foot_force=sample.foot_force, contact=estimate.contact, sticks=remote_sticks(sample.remote),
                      target_sequence=target_sequence,
                      tick_ms=tick_ms)
        for name, value in values.items():
            self.rows[name].append(np.copy(value))

    def save(self):
        if not self.rows['time']:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, **{name: np.asarray(rows) for name, rows in self.rows.items()})
        return self.path


def wait_for_first_state(io, timeout):
    """Block until the first LowState; nothing is published before it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if io.latest() is not None:
            return True
        time.sleep(0.01)
    return False


def mode_name(value):
    return Mode(int(value)).name.lower()
