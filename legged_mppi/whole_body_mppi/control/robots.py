"""Per-robot leg limits, PD gains and task scenes for gait-based MPPI.

All vectors use the MuJoCo actuator order FR, FL, RR, RL x (hip, thigh, calf),
which is also qpos[7:19] and the row order of the gait reference files.
"""
from dataclasses import dataclass

from whole_body_mppi.utils.tasks import DEFAULT_MODEL_PATH, DEFAULT_SIM_PATH

LEGS = ('FR', 'FL', 'RR', 'RL')
JOINT_NAMES = tuple(f'{leg}_{part}_joint' for leg in LEGS for part in ('hip', 'thigh', 'calf'))


@dataclass(frozen=True)
class RobotProfile:
    name: str
    model_path: str  # Flat-ground MPPI rollout scene, relative to the package root.
    sim_path: str    # Flat-ground simulation scene, relative to the package root.
    action_min: tuple
    action_max: tuple
    initial_action: tuple
    kp: float  # Joint PD sent with every position target; the model actuators use the same gains.
    kd: float


GO1 = RobotProfile(
    name='go1', model_path=DEFAULT_MODEL_PATH, sim_path=DEFAULT_SIM_PATH,
    action_min=(-0.863, -0.686, -2.818) * 4,
    action_max=(0.863, 4.501, -0.888) * 4,
    initial_action=(-0.3, 1.34, -2.83, 0.3, 1.34, -2.83) * 2,
    kp=55.0, kd=3.0)

GO2 = RobotProfile(
    name='go2',
    model_path='models/go2/go2_scene_mppi_pyr.xml',
    sim_path='models/go2/go2_scene_mppi.xml',
    # Front and rear thigh ranges differ on Go2.
    action_min=(-1.0472, -1.5708, -2.7227) * 2 + (-1.0472, -0.5236, -2.7227) * 2,
    action_max=(1.0472, 3.4907, -0.83776) * 2 + (1.0472, 4.5379, -0.83776) * 2,
    initial_action=(-0.3, 1.3, -2.7, 0.3, 1.3, -2.7) * 2,
    # Fixed-stand gains already validated on the real Go2 (quadruped_ros2_control real profile).
    kp=80.0, kd=3.5)

ROBOTS = {'go1': GO1, 'go2': GO2}

# Go2 counterpart of every Go1 scene in utils/tasks.py: same obstacles, Go2 robot.
GO2_SCENES = {
    DEFAULT_MODEL_PATH: GO2.model_path,
    DEFAULT_SIM_PATH: GO2.sim_path,
    'models/go1/go1_scene_mppi_pyr_big_box.xml': 'models/go2/go2_scene_mppi_pyr_big_box.xml',
    'models/go1/go1_scene_mppi_stairs.xml': 'models/go2/go2_scene_mppi_stairs.xml',
    'models/go1/go1_scene_mppi_pyr_climb_box_hw.xml': 'models/go2/go2_scene_mppi_pyr_climb_box_hw.xml',
    'models/go1/go1_scene_mppi_pyr_push_box_14in.xml': 'models/go2/go2_scene_mppi_pyr_push_box_14in.xml',
}


def get_robot(robot):
    if robot not in ROBOTS:
        raise ValueError(f'Unknown robot: {robot}. Available: {sorted(ROBOTS)}')
    return ROBOTS[robot]


def resolve_task_paths(task, task_data, robot):
    """Return (model_path, sim_path) of a task for the robot; Go2 uses its counterpart scenes."""
    model_path, sim_path = task_data['model_path'], task_data['sim_path']
    if robot != 'go2':
        return model_path, sim_path
    if model_path not in GO2_SCENES or sim_path not in GO2_SCENES:
        raise ValueError(f"Task '{task}' has no Go2 scene; add it to GO2_SCENES in control/robots.py")
    return GO2_SCENES[model_path], GO2_SCENES[sim_path]


def flat_ground_tasks(tasks):
    """Task names on flat ground: all the Go2 hardware runtime may run (its estimator assumes it)."""
    return [name for name, data in tasks.items()
            if data['model_path'] == DEFAULT_MODEL_PATH and data['sim_path'] == DEFAULT_SIM_PATH]
