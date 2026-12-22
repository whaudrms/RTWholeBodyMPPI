# Control code structure

All paths below are relative to `legged_mppi/whole_body_mppi/control/`.

| Path | Responsibility |
| --- | --- |
| `controllers/` | Task controllers (`MPPI`, `MPPI_box_push`, base `BaseMPPI`): goal transitions, body/joint references, robot setup and state layouts |
| `controllers/configs/` | Task YAML settings (weights and solver parameters) |
| `costs/` | Locomotion and locomanipulation cost calculations and quaternion errors |
| `solvers/` | One module per optimization method (MPPI, DIAL-MPC, CMA-MPPI, MPOPI, MBD), shared solver state and warm start, rollout budget, knots and weights |
| `rollouts/` | MuJoCo batch integration and worker pool lifecycle |
| `gait_scheduler/` | Gait scheduling and gait assets |
| `robots.py` | Per-robot (Go1, Go2) joint limits, PD gains and task scenes (`GO2_SCENES`: Go1 scene -> Go2 scene) |
| `../utils/tasks.py` | Task registry (`TASKS`, `get_task`) |

Class and module names follow the original repository; only the solver,
cost and rollout code moved out of the controllers into their own modules.

## Task controllers

```python
from whole_body_mppi.control.controllers.mppi_locomotion import MPPI
from whole_body_mppi.control.controllers.mppi_locomanipulation import MPPI_box_push
from whole_body_mppi.control.solvers.options import apply_mppi_mode

controller = MPPI('walk_straight')
apply_mppi_mode(controller, 'cma-mppi')
# action = controller.update(obs)
controller.shutdown()
```

Task definitions live in `utils/tasks.py`. Its `config_path` values are
relative to `control/controllers/`; model and simulation paths are relative to
`whole_body_mppi/`. Edit weights and solver settings in `controllers/configs/`.

`MPPI` and `MPPI_box_push` inherit the shared `BaseMPPI` and their cost mixin
(`LocomotionCost`, `LocomanipulationCost`). The controller prepares the current
references and implements `task_cost(states, actions)` for its state layout.
`BaseMPPI.solve_task` calls the solver, advances the gait once, and commits the
final plan once. Selected-plan evaluation uses the same task-specific state
layout as planning.

## Solver boundary

`MPPISolver` (`solvers/base.py`) receives an already configured MuJoCo model,
solver parameters, action limits, and an initial action. It has no Go1 limits,
gait files, task registry, or reference/cost generation. It owns the state all
methods share (warm-start plan, rollout buffers, random generator), and
`optimize_actions(obs, evaluate_cost)` runs the solver module selected by
`mppi_mode` (no mode: DIAL-MPC with the YAML settings). The callback receives
candidate actions and can use `solver.state_rollouts`.

| Mode | Module | Method |
| --- | --- | --- |
| `--mppi` | `solvers/mppi.py` | One batch with fixed Gaussian noise (RT-MPPI) |
| `--dial-mpc` (default) | `solvers/dial_mpc.py` | Iterative MPPI with annealed noise |
| `--cma-mppi` | `solvers/cma_mppi.py` | Learned diagonal covariance, kept across cycles |
| `--mpopi` | `solvers/mpopi.py` | Elite full-covariance proposal, then one MPPI batch |
| `--mbd` | `solvers/mbd.py` | Model-based diffusion with a Monte Carlo score |

Every solver module has the same layout: `NAME` and `HELP` (its CLI flag),
optional `setup(agent, params)` (its YAML section and validation),
`reset(agent)` (its adaptation state and diagnostics) and `configure(agent)`
(overrides when its mode is selected), and `optimize(agent, obs, evaluate_cost)`.
The modules are registered in `SOLVERS` (`solvers/__init__.py`), and
`solvers/options.py` builds the CLI flags from it. The rollout budget,
knot/spline handling and cost weights the modules share live in
`solvers/common.py`. DIAL-MPC reuses the MPPI update with its annealed noise.
A new solver is one module plus one entry in `SOLVERS`.

`commit_plan(actions)` stores the selected trajectory and shifts the mean
warm start by one step. CMA's covariance shift remains inside its update;
reset and resize clear the adaptation state. `rollout_func` delegates batch
integration to a separate `MujocoRollout` instance.

## Execution

Existing script names and `--mppi`, `--dial-mpc`, `--cma-mppi`, `--mpopi`, `--mbd` options are
unchanged, and the original imports (`controllers.mppi_locomotion.MPPI`,
`controllers.mppi_locomanipulation.MPPI_box_push`, `utils.tasks`) are the
implementation modules themselves.

```bash
PYTHONPATH=legged_mppi python legged_mppi/scripts/simulate_mppi.py --task walk_straight --cma-mppi
PYTHONPATH=legged_mppi python -m unittest discover -s legged_mppi/tests -v
```

MPOPI elite proposal adaptation is described in [mpopi.md](mpopi.md).

Model-based diffusion is described in [mbd.md](mbd.md).

## Shared rollout budget

`n_samples` is the total number of candidate trajectories per control update
for MPPI, DIAL, CMA-MPPI, MPOPI and MBD. `sample_counts` in `solvers/common.py` partitions it
across iterations: 10/3 -> [4, 3, 3], 30/3 -> [10, 10, 10]. MPPI uses one
iteration and the full budget. Require at least two candidates per iteration.
The task cost sees only the active rollout buffer at each iteration.
`iteration_sample_counts` records the allocation. Changing iteration count
keeps total candidate evaluations and physics steps (`n_samples * horizon`)
constant. Stage barriers and contact-dependent runtime can still differ.
Selected-plan diagnostic evaluation in the simulator remains one extra
trajectory outside this optimization budget, equally for every mode.
