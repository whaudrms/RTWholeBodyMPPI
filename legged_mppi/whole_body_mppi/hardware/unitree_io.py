"""Go2 low-level DDS I/O with unitree_sdk2py: rt/lowstate in, rt/lowcmd out.

Motor index i of LowState/LowCmd is actuator i of the MPPI model: the Go2 motor order
FR, FL, RR, RL x (hip, thigh, calf) is the order of robots.JOINT_NAMES. The SDK is
imported here only, so the rest of the runtime works (and is tested) without it.
"""
import threading
import time
from dataclasses import dataclass

import numpy as np

NUM_MOTORS = 12
MOTOR_MODE_SERVO = 0x01   # PMSM servo mode; 0x00 would leave the motor unpowered


@dataclass(frozen=True)
class LowStateSample:
    received: float          # time.monotonic() at reception
    tick: int                # robot millisecond counter
    q: np.ndarray            # (12,)
    dq: np.ndarray
    tau: np.ndarray
    quat: np.ndarray         # IMU orientation wxyz
    gyro: np.ndarray         # body angular velocity
    acc: np.ndarray          # body specific force (includes gravity)
    foot_force: np.ndarray   # (4,) FR, FL, RR, RL
    remote: bytes            # 40-byte wireless remote frame


def sample_from_lowstate(msg, received):
    motors = msg.motor_state
    imu = msg.imu_state
    return LowStateSample(
        received=received, tick=int(msg.tick),
        q=np.array([motors[i].q for i in range(NUM_MOTORS)]),
        dq=np.array([motors[i].dq for i in range(NUM_MOTORS)]),
        tau=np.array([motors[i].tau_est for i in range(NUM_MOTORS)]),
        quat=np.array(imu.quaternion, dtype=float), gyro=np.array(imu.gyroscope, dtype=float),
        acc=np.array(imu.accelerometer, dtype=float), foot_force=np.array(msg.foot_force, dtype=float),
        remote=bytes(msg.wireless_remote))


def import_sdk():
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
    except ImportError as error:
        raise ImportError('unitree_sdk2py is required for the Go2 hardware runtime; '
                          'see legged_mppi/whole_body_mppi/hardware/README.md') from error
    return dict(ChannelFactoryInitialize=ChannelFactoryInitialize, ChannelPublisher=ChannelPublisher,
                ChannelSubscriber=ChannelSubscriber, LowCmd_=LowCmd_, LowState_=LowState_,
                new_lowcmd=unitree_go_msg_dds__LowCmd_, CRC=CRC)


def initialize_dds(domain, interface):
    """Once per process, before any channel or client."""
    import_sdk()['ChannelFactoryInitialize'](domain, interface)


def new_lowcmd(sdk):
    cmd = sdk['new_lowcmd']()
    cmd.head[0], cmd.head[1] = 0xFE, 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for motor in cmd.motor_cmd:
        motor.mode = MOTOR_MODE_SERVO
        motor.q = motor.dq = motor.kp = motor.kd = motor.tau = 0.0
    return cmd


def fill_lowcmd(cmd, command):
    """Copy a fsm.MotorCommand into the first 12 motor commands."""
    for i in range(NUM_MOTORS):
        motor = cmd.motor_cmd[i]
        motor.mode = MOTOR_MODE_SERVO
        motor.q = float(command.q[i])
        motor.dq = float(command.dq[i])
        motor.kp = float(command.kp[i])
        motor.kd = float(command.kd[i])
        motor.tau = float(command.tau[i])


class UnitreeLowLevelIO:
    """Newest LowState (from the DDS callback thread) and LowCmd publishing."""

    def __init__(self):
        sdk = import_sdk()
        self._lock = threading.Lock()
        self._latest = None
        self._crc = sdk['CRC']()
        self._cmd = new_lowcmd(sdk)
        self._publisher = sdk['ChannelPublisher']('rt/lowcmd', sdk['LowCmd_'])
        self._publisher.Init()
        self._subscriber = sdk['ChannelSubscriber']('rt/lowstate', sdk['LowState_'])
        self._subscriber.Init(self._on_lowstate, 1)
        self.received = 0

    def _on_lowstate(self, msg):
        sample = sample_from_lowstate(msg, time.monotonic())
        with self._lock:
            self._latest = sample
            self.received += 1

    def latest(self):
        with self._lock:
            return self._latest

    def write(self, command):
        fill_lowcmd(self._cmd, command)
        self._cmd.crc = self._crc.Crc(self._cmd)
        return self._publisher.Write(self._cmd)

    def close(self):
        self._subscriber.Close()
        self._publisher.Close()


def official_mode(release=False, timeout=3.0):
    """Name of the active official locomotion mode ('' when released).

    With release=True an active mode is released and the release verified. The body must
    be supported first: without the official controller the robot drops.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    client = MotionSwitcherClient()
    client.SetTimeout(timeout)
    client.Init()
    code, data = client.CheckMode()
    if code != 0:
        raise RuntimeError(f'CheckMode failed ({code}): cannot tell whether the official controller runs')
    mode = (data or {}).get('name', '')
    if not release or not mode:
        return mode
    code, _ = client.ReleaseMode()
    if code != 0:
        raise RuntimeError(f'ReleaseMode failed ({code})')
    for _ in range(10):
        time.sleep(0.2)
        code, data = client.CheckMode()
        if code != 0:
            raise RuntimeError(f'CheckMode failed ({code}) while verifying the release')
        mode = (data or {}).get('name', '')
        if not mode:
            return ''
    raise RuntimeError(f'official mode "{mode}" is still active after ReleaseMode')
