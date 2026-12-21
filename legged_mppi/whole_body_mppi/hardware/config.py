"""Go2 hardware runtime settings (configs/go2_hardware.yml), validated on load."""
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from whole_body_mppi.control.robots import GO2

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / 'configs' / 'go2_hardware.yml'
NUM_JOINTS = 12


@dataclass(frozen=True)
class StandConfig:
    kp: float
    kd: float
    pose: tuple          # 12 joint positions, actuator order FR, FL, RR, RL
    blend_time: float
    ready_after: float


@dataclass(frozen=True)
class GuardConfig:
    command_timeout: float
    first_command_timeout: float
    entry_ramp_time: float
    max_entry_error: float
    max_target_step: float
    max_tilt: float


@dataclass(frozen=True)
class EstimatorConfig:
    foot_force_threshold: float
    foot_radius: float
    imu_process_noise_position: float
    imu_process_noise_velocity: float
    foot_process_noise_position: float
    foot_sensor_noise_position: float
    foot_sensor_noise_velocity: float
    foot_height_sensor_noise: float
    swing_noise_scale: float
    rolling_contact_compensation: bool


@dataclass(frozen=True)
class TeleopConfig:
    """Task teleop_hw: the remote sticks move the target pose (hardware/teleop.py)."""
    deadzone: float        # stick magnitude read as 0 (then linear from 0 to 1 at full tilt)
    max_speed_x: float     # [m/s] full tilt of ly (forward/back)
    max_speed_y: float     # [m/s] full tilt of lx (sideways)
    max_yaw_rate: float    # [rad/s] full tilt of rx
    max_lead: float        # [m] largest distance of the target from the robot
    max_yaw_lead: float    # [rad] largest yaw of the target relative to the robot


@dataclass(frozen=True)
class HardwareConfig:
    control_rate: float
    mppi_rate: float
    state_timeout: float
    first_state_timeout: float
    passive_kd: float
    stand: StandConfig
    guard: GuardConfig
    estimator: EstimatorConfig
    height_offset: float
    teleop: TeleopConfig
    # From robots.GO2, not from the YAML: the gains and limits MPPI plans with.
    mppi_kp: float = GO2.kp
    mppi_kd: float = GO2.kd
    joint_lower: tuple = GO2.action_min
    joint_upper: tuple = GO2.action_max


def _section(data, name, cls):
    values = data.get(name)
    if not isinstance(values, dict):
        raise ValueError(f'{name}: expected a mapping')
    expected = {f.name for f in fields(cls)}
    unknown, missing = set(values) - expected, expected - set(values)
    if unknown or missing:
        raise ValueError(f'{name}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}')
    return values


def _positive(name, value):
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f'{name} must be positive, got {value}')


def load_config(path=None):
    """Read the runtime settings; path defaults to configs/go2_hardware.yml."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path) as stream:
        data = yaml.safe_load(stream)
    top = {'control_rate', 'mppi_rate', 'state_timeout', 'first_state_timeout',
           'passive', 'stand', 'mppi', 'estimator', 'task_frame', 'teleop'}
    if set(data) != top:
        raise ValueError(f'{path}: expected top-level keys {sorted(top)}, got {sorted(data)}')

    stand = _section(data, 'stand', StandConfig)
    pose = tuple(float(v) for v in stand['pose'])
    if len(pose) == 3:
        pose = pose * 4
    if len(pose) != NUM_JOINTS:
        raise ValueError('stand.pose: give 3 values (every leg) or 12')
    stand = StandConfig(**{**stand, 'pose': pose})
    guard = GuardConfig(**{k: float(v) for k, v in _section(data, 'mppi', GuardConfig).items()})
    estimator_values = _section(data, 'estimator', EstimatorConfig)
    estimator = EstimatorConfig(**{k: (bool(v) if k == 'rolling_contact_compensation' else float(v))
                                   for k, v in estimator_values.items()})
    passive = data['passive']
    if set(passive) != {'kd'}:
        raise ValueError('passive: expected only kd')
    teleop = TeleopConfig(**{k: float(v) for k, v in _section(data, 'teleop', TeleopConfig).items()})
    task_frame = data['task_frame']
    if set(task_frame) != {'height_offset'}:
        raise ValueError('task_frame: expected only height_offset')

    config = HardwareConfig(
        control_rate=float(data['control_rate']), mppi_rate=float(data['mppi_rate']),
        state_timeout=float(data['state_timeout']), first_state_timeout=float(data['first_state_timeout']),
        passive_kd=float(passive['kd']), stand=stand, guard=guard, estimator=estimator,
        height_offset=float(task_frame['height_offset']), teleop=teleop)
    validate(config)
    return config


def validate(config):
    for name in ('control_rate', 'mppi_rate', 'state_timeout', 'first_state_timeout'):
        _positive(name, getattr(config, name))
    if config.control_rate < config.mppi_rate:
        raise ValueError('control_rate must not be below mppi_rate')
    for name in ('kp', 'kd', 'blend_time', 'ready_after'):
        _positive(f'stand.{name}', getattr(config.stand, name))
    for f in fields(GuardConfig):
        value = getattr(config.guard, f.name)
        if f.name == 'entry_ramp_time':
            if not (np.isfinite(value) and value >= 0):
                raise ValueError('mppi.entry_ramp_time must be >= 0')
        else:
            _positive(f'mppi.{f.name}', value)
    if config.guard.command_timeout < 1.0 / config.mppi_rate:
        raise ValueError('mppi.command_timeout must be at least one MPPI period')
    if not (0 <= config.passive_kd <= 10):
        raise ValueError('passive.kd must be within [0, 10]')
    if not (0 <= config.teleop.deadzone < 0.5):
        raise ValueError('teleop.deadzone must be within [0, 0.5)')
    for f in fields(TeleopConfig):
        if f.name != 'deadzone':
            _positive(f'teleop.{f.name}', getattr(config.teleop, f.name))
    if config.estimator.swing_noise_scale < 1:
        raise ValueError('estimator.swing_noise_scale must be >= 1')
    lower, upper = np.asarray(config.joint_lower), np.asarray(config.joint_upper)
    pose = np.asarray(config.stand.pose)
    if np.any(pose < lower) or np.any(pose > upper):
        raise ValueError('stand.pose is outside the Go2 joint limits')
