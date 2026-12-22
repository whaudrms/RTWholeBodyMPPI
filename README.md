# Whole-Body MPPI

Sampling-based whole-body control for quadruped robots, in MuJoCo simulation and on hardware.

This repository builds on [RTWholeBodyMPPI](https://github.com/jrapudg/RTWholeBodyMPPI) by Juan Alvarez-Padilla et al. ([paper](https://arxiv.org/abs/2409.10469), [project page](https://whole-body-mppi.github.io/)), the Go1 MPPI controller for walking, climbing and box pushing. It adds:

- **Five solvers** behind one interface: MPPI, DIAL-MPC, CMA-MPPI, MPOPI and model-based diffusion ([Solvers](#solvers)).
- **Unitree Go2**: a MuJoCo model with scenes for the same tasks, and a hardware runtime for flat ground over unitree_sdk2 without ROS ([Hardware: Go2](#unitree-go2-unitree_sdk2-no-ros)).
- **Separate modules** for controllers, costs, solvers and rollouts ([Code organization](#code-organization)).

![MPPI](./animations/mppi.gif)

## Contents
- [Installation](#installation)
- [Simulation](#simulation)
- [Solvers](#solvers)
- [Hardware](#hardware)
- [Configuration](#configuration)
- [Code organization](#code-organization)
- [Tests](#tests)
- [Release notes](#release-notes)
- [License](#license)
- [Citation](#citation)

## Installation

### Simulation

Requires Python 3.9 or higher and [Conda](https://docs.conda.io/en/latest/) (recommended for managing environments).

```bash
git clone https://github.com/whaudrms/CORA_WBMPPI.git
cd CORA_WBMPPI
conda create --name wb-mppi python=3.9 -y
conda activate wb-mppi
pip install -e legged_mppi
```

The Go2 setup script expects the environment name `wb-mppi`; for another name, set `GO2_MPPI_CONDA_ENV`.
The notebooks also need Jupyter (`pip install notebook`).

### Go2 hardware

Only the Go2 runtime (`run_mppi_go2.py` and its setup scripts, for the robot or the `unitree_mujoco` simulator) needs the Unitree SDK; `simulate_mppi.py` and the notebooks do not. It is not installed with `legged_mppi`. In the same environment, from the repository root:

```bash
pip install cyclonedds==0.10.5
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git ../unitree_sdk2_python
pip install --no-deps -e ../unitree_sdk2_python
```

Keep `--no-deps`: the SDK pins `cyclonedds` 0.10.2, which pip would build from source. Check the installation with:

```bash
python -c "import mujoco, unitree_sdk2py"
```

### Go1 hardware (ROS 1)

The Go1 interface is based on [legged_control](https://github.com/ShuoYangRobotics/legged_control) by ShuoYangRobotics and runs in Docker. On x86-64, open the project with the VSCode Dev Containers extension: it pulls the image and starts the container `legged_mppi_ctrl_container_go1`. Use a VSCode terminal, or:

```bash
docker exec -it legged_mppi_ctrl_container_go1 /bin/zsh
```

## Simulation

Run from the repository root:

```bash
python legged_mppi/scripts/simulate_mppi.py --task stairs
python legged_mppi/scripts/simulate_mppi.py --task walk_straight --robot go2
python legged_mppi/scripts/simulate_mppi.py --task walk_straight --cma-mppi --headless --steps 500
```

In the Go1 container: `rosrun legged_mppi simulate_mppi.py --task <task>`.

| Option | Meaning |
|---|---|
| `--task` | task name, see below (required) |
| `--robot {go1,go2}` | robot model (default `go1`) |
| `--mppi`, `--dial-mpc`, `--cma-mppi`, `--mpopi`, `--mbd` | solver, see [Solvers](#solvers) |
| `--steps N` | number of 10 ms control periods (default 2000) |
| `--headless` | no viewer and no plots |
| `--no-plot` | viewer, but no plots and no cost log (`legged_mppi/whole_body_mppi/analysis/`) |
| `--initial-key {home,sit,tune}` | start pose (default `home`) |

### Tasks

| Task | Go1 | Go2 | Run with |
|---|:---:|:---:|---|
| `stand`, `walk_straight`, `walk_octagon` | ✓ | ✓ | `simulate_mppi.py` |
| `big_box`, `stairs` | ✓ | ✓ (simulation only) | `simulate_mppi.py` |
| `stand_hw`, `walk_straight_hw`, `walk_octagon_hw` | ✓ | ✓ | `simulate_mppi.py`, hardware scripts |
| `climb_box_hw` | ✓ | ✓ (simulation only) | `simulate_mppi.py`, Go1: `run_mppi_locomotion.py` |
| `teleop_hw` | | ✓ | `run_mppi_go2.py` |
| `push_box` | ✓ | ✓ (simulation only) | `simulate_mppi.py`, Go1: [MPPI_tasks_push.ipynb](legged_mppi/notebooks/MPPI_tasks_push.ipynb) |
| `push_box_hw` | ✓ | | `run_mppi_locomanipulation.py` |

The `_hw` tasks use the hardware settings (`*_hw.yml`). The Go2 hardware runtime accepts flat-ground tasks only, because its state estimator assumes a flat floor. Sources and fitted values of the Go2 model and its scenes: [Go2 model](legged_mppi/whole_body_mppi/models/go2/README.md).

### Go1 results (upstream)

| Walk straight | Walk octagon |
|:---:|:---:|
| ![](./animations/walk_straight.gif) | ![](./animations/walk_octagon.gif) |

| Big box | Stairs |
|:---:|:---:|
| ![](./animations/big_box.gif) | ![](./animations/stairs.gif) |

| Push a box |
|:---:|
| ![](./animations/push_box.gif) |

### Notebooks

- [MPPI_tasks.ipynb](legged_mppi/notebooks/MPPI_tasks.ipynb): locomotion tasks
- [MPPI_tasks_push.ipynb](legged_mppi/notebooks/MPPI_tasks_push.ipynb): box pushing

## Solvers

All solvers use the same task references, costs and rollout budget. `n_samples` is the total number of rollouts per control update, split across the iterations (30 samples and 3 iterations: 10 + 10 + 10).

| Flag | Method | Kept between updates |
|---|---|---|
| `--mppi` | [MPPI](https://arxiv.org/abs/2409.10469): one batch with fixed Gaussian noise | plan |
| `--dial-mpc` (default) | [DIAL-MPC](https://arxiv.org/abs/2409.15610): iterations with annealed noise | plan |
| `--cma-mppi` | MPPI with an adapted diagonal covariance ([docs](legged_mppi/docs/cma_mppi.md)) | plan, covariance |
| `--mpopi` | [MPOPI](https://arxiv.org/abs/2508.11917): elites adapt the full covariance, then one MPPI batch ([docs](legged_mppi/docs/mpopi.md)) | plan |
| `--mbd` | [Model-based diffusion](https://arxiv.org/abs/2407.01573) with a Monte Carlo score ([docs](legged_mppi/docs/mbd.md)) | plan |

The flags work in every simulation and hardware script and exclude each other.

> [!WARNING]
> `--mbd` is for simulation only. With the current settings Go2 falls even while standing, so `run_mppi_go2.py` refuses it on the robot.

Update times and tracking of each solver on Go2: [Go2 hardware runtime, Optimizer](legged_mppi/whole_body_mppi/hardware/README.md#optimizer).

## Hardware

### Unitree Go2 (unitree_sdk2, no ROS)

> [!WARNING]
> Experimental. The validation results documented so far come from the `unitree_mujoco` simulator, not from the robot. Support the body, start with `stand_hw`, and read the [operating procedure and safety behavior](legged_mppi/whole_body_mppi/hardware/README.md) first.

`run_mppi_go2.py` runs MPPI on a Go2 over DDS, with its own state estimator, stand-up and safety checks. The same program drives the [`unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) simulator.

```bash
# Replace enp52s0 with the Ethernet interface connected to the robot.
source legged_mppi/scripts/setup_go2.bash enp52s0    # network, conda env, release of the official controller (asks first)
python legged_mppi/scripts/run_mppi_go2.py --interface enp52s0 --task stand_hw
```

| Keyboard | Remote | Action |
|---|---|---|
| `2` | L2 + A | stand up; from MPPI, back to stand |
| `4` | L2 + Y | start MPPI |
| `1`, space | SELECT or B | passive |
| `q` | | passive, then quit |

With `--task teleop_hw` the remote sticks drive the robot: left stick forward/back and sideways, right stick turning.

`legged_mppi/ros2/` holds a ros2_control FSM state (`StateMPPI`) that forwards joint targets from an external MPPI node. It is not wired up yet: the ROS 2 MPPI node does not exist.

### Unitree Go1 (ROS 1)

| Walk octagon | Climb box | Push a box |
|:---:|:---:|:---:|
| ![](./animations/walk_hw.gif) | ![](./animations/climb_hw.gif) | ![](./animations/push_hw.gif) |

1. Start Gazebo, or the robot interface:

   ```bash
   roslaunch legged_controllers bringup_empty_world.launch   # Gazebo
   roslaunch legged_controllers bringup_hw.launch            # robot
   ```

2. Start the controller:

   ```bash
   rosrun legged_mppi run_mppi_locomotion.py --task stand_hw --pose_source ekf
   rosrun legged_mppi run_mppi_locomanipulation.py           # box pushing, needs Optitrack
   ```

   Tasks: `stand_hw`, `walk_straight_hw`, `walk_octagon_hw`, `climb_box_hw`.
   Pose sources: `ekf`, `gazebo` (Gazebo only), `mocap` (with the Optitrack node).

3. Check that the controller runs at 100 Hz:

   ```bash
   rostopic hz /joint_controller_FL_calf/cmd
   ```

## Configuration

### Tasks

Tasks are dictionaries in [tasks.py](legged_mppi/whole_body_mppi/utils/tasks.py):

| Parameter | Description |
|---|---|
| `goal_pos` | goal positions `[x, y, z]` |
| `default_orientation` | orientation quaternion `[w, x, y, z]` |
| `cmd_vel` | velocity reference `[x, y]` in the body frame at each goal |
| `goal_thresh` | distance at which each goal counts as reached [m] |
| `desired_gait` | gait at each goal: `in_place`, `walk`, `walk_fast`, `trot` |
| `waiting_times` | control steps to wait at each goal (100 steps = 1 s) |
| `tracking_mode` | optional; `pose` follows an external target pose instead of the goals (`teleop_hw`) |
| `model_path`, `sim_path` | rollout and simulation scenes, relative to `whole_body_mppi/` |
| `config_path` | settings file, relative to `whole_body_mppi/control/controllers/` |

### Controller settings

Each task's YAML file is in [controllers/configs](legged_mppi/whole_body_mppi/control/controllers/configs). The top-level keys are shared by every solver:

| Key | Description |
|---|---|
| `dt`, `horizon` | time step [s] and number of prediction steps |
| `n_samples` | total rollouts per control update; at least `2 * n_iterations` |
| `n_iterations` | iterations per update (`--mppi` always uses one) |
| `lambda` | temperature: lower values favor the best rollouts more strongly |
| `noise_sigma` | sampling noise per joint [rad]; waypoint tasks replace it with a value per gait once the first goal is reached (`MPPI.next_goal`) |
| `sample_type`, `n_knots` | `cubic` samples spline knots, `normal` every step |
| `n_workers`, `seed` | rollout threads and random seed |
| `Q_diag`, `R_diag` | state and control cost weights (box pushing: `Q_robot`, `Q_box`, `R_diag`) |

Each solver's own settings are in its section: `dial_mpc:`, `cma_mppi:`, `mpopi:`, `mbd:`. Unset keys keep the defaults in `control/solvers/<solver>.py`.

A section can set its own `lambda`, because the solvers scale costs differently. MPPI and DIAL-MPC divide by the cost range of the batch, CMA-MPPI by its standard deviation, and MPOPI and MBD use raw costs. A `lambda` tuned for one solver does not carry over to another.

## Code organization

```text
├── legged_mppi/                 Python package, scripts, docs and tests
│   ├── scripts/                 simulation and hardware entry points
│   ├── notebooks/
│   ├── docs/                    control structure and solver notes
│   ├── tests/
│   ├── ros2/                    StateMPPI bridge (not wired up)
│   └── whole_body_mppi/
│       ├── control/             controllers, costs, solvers, rollouts, gaits
│       ├── hardware/            Go2 runtime (unitree_sdk2)
│       ├── interface/           MuJoCo simulator
│       ├── models/              Go1 and Go2 models and scenes
│       └── utils/               task registry, transforms
├── legged_*/, qpoases_catkin/, unitree_legged_msgs/   Go1 ROS 1 stack
├── mocap_optitrack/, qpos_visualizer/                 motion capture, visualization
└── animations/
```

Module boundaries, and how to add a solver: [control structure guide](legged_mppi/docs/control_structure.md).

## Tests

```bash
PYTHONPATH=legged_mppi python -m unittest discover -s legged_mppi/tests
```

## Release notes

**This repository**
- 2026/12: Go2 model, obstacle and box pushing scenes, and hardware runtime with remote driving; box pushing in `simulate_mppi.py`; one module per solver, with its own settings section.
- 2026/10: DIAL-MPC, CMA-MPPI, MPOPI and model-based diffusion solvers.

**Upstream**
- 2025/05/17: Go1 hardware interface, EKF state estimation, Optitrack motion capture.
- 2024/11/21: first release: Go1 locomotion, stair climbing and box pushing in simulation, with notebooks.

## License

[MIT License](./LICENSE). The robot models carry their own licenses: [Go1](legged_mppi/whole_body_mppi/models/go1/LICENSE), [Go2](legged_mppi/whole_body_mppi/models/go2/LICENSE).

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{alvarez2025realtime,
  title={Real-Time Whole-Body Control of Legged Robots with Model-Predictive Path Integral Control},
  author={Alvarez-Padilla, Juan and Zhang, John Z. and Kwok, Sofia and Dolan, John M. and Manchester, Zachary},
  url={https://arxiv.org/abs/2409.10469},
  booktitle={IEEE International Conference on Robotics and Automation},
  year={2025},
}
```
