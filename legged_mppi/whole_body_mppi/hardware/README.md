# Go2 hardware runtime

Runs the gait MPPI of this package on a Unitree Go2 over unitree_sdk2 DDS, without ROS.
The same program drives the `unitree_mujoco` simulator for sim2sim tests.

```
 this process (500 Hz)                                     MPPI process (100 Hz)
 rt/lowstate ─> estimator ─> state machine ─> rt/lowcmd     task frame ─> LocomotionController
                  │             ▲  guard                        ▲                │
                  └─ shared state ┼──────────────────────────────┘                │
                                 └──────────── shared targets <──────────────────┘
 keyboard / Unitree remote ─> state machine
```

- **Two processes.** MuJoCo rollout threads never hold the GIL of the 500 Hz loop. The loop is the
  parent: when the MPPI process dies or stalls, its targets go stale and the loop goes passive.
- **Motor order.** LowCmd/LowState motor `i` is MPPI actuator `i`: FR, FL, RR, RL x (hip, thigh, calf).
- **Gains.** MPPI targets are sent with `robots.GO2.kp/kd` (80 / 3.5), the gains of the MuJoCo
  actuators MPPI plans with (`tests/test_go2_model.py` keeps them equal).
- **Task frame.** Every MPPI start fixes a frame at the current base pose: the hardware tasks'
  waypoints are relative to where the robot stands, +x ahead.

## Where the parts come from

The robot-side parts are ports of the real-robot profile already validated with
`quadruped_ros2_control` (OCS2 Go2 stack), so the values are known to work on this robot:

| Here | Origin |
|---|---|
| `unitree_io.py` LowCmd header, motor mode 0x01, CRC | `HardwareUnitree.cpp` |
| `unitree_io.official_mode`, `scripts/go2_mode_check.py` | `go2_mode_check.cpp` |
| `estimator.py` linear Kalman filter (blind, flat ground) | `LinearKalmanFilter.cpp`, `task.info kalmanFilter` |
| `fsm.py` passive (kd 3.5), stand-up blend (kp 80, kd 3.5, tanh 1.2 s) | `StatePassive`, `BaseFixedStand`, `robot_control.yaml` |
| `fsm.py` LowState stale -> passive (50 ms) | `StateWatchdog.h` |
| `fsm.RemoteCommands` key bits and combinations | `RcMapper.h` |
| `safety.py` target guard | the MPPI controller state written for that stack |
| `scripts/setup_go2.bash` (network, release, terminal environment) | `prepare_real.bash`, `setup_quadruped.sh` |

Leg kinematics for the estimator come from the Go2 MuJoCo model of this package instead of pinocchio.

## Install

`unitree_sdk2py` is not on PyPI. In the environment that runs MPPI (Python >= 3.8):

```bash
pip install cyclonedds==0.10.5          # binary wheel with the DDS library
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
pip install --no-deps -e unitree_sdk2_python   # its setup.py pins cyclonedds 0.10.2 (source build)
pip install -e legged_mppi
```

## Operating

Keys are those of the OCS2 Go2 stack, so the procedure is the same.

| Keyboard | Remote | Action |
|---|---|---|
| `2` | L2 + A | passive -> stand up (1.8 s) |
| `4` | L2 + Y | stand -> MPPI (only after the stand-up finished) |
| `1`, space | SELECT or B | passive from any state |
| `2` | L2 + A | MPPI -> stand |
| `q` | | passive, then quit |

Real robot, robot lying down and supported:

```bash
source legged_mppi/scripts/setup_go2.bash enp52s0    # network, conda env, release (asks first)
python legged_mppi/scripts/run_mppi_go2.py --interface enp52s0 --task stand_hw
#   2 -> wait for the stand-up -> 4 -> ... -> 1
```

`setup_go2.bash` uses the same NetworkManager profile as go2_ws `prepare_real.bash`
(`go2-real-<interface>`, PC 192.168.123.99/24). Other modes: `--network-only` keeps the official
controller running (then start the runner with `--release-official-mode`); `--env-only` only sets up
the terminal (more terminals, the simulator). `scripts/go2_mode_check.py enp52s0` reads the official
mode without changing it.

The runner refuses to start while the official controller is active (unless
`--release-official-mode`), sends nothing before the first LowState, and sends passive damping for
0.5 s whenever it exits (`q` or Ctrl-C; a second Ctrl-C cannot cut that short). While it runs, the
terminal does not echo and only single key presses count: pasted text and arrow/function keys are
ignored, and Ctrl-Z is ignored (a suspended loop would leave the motors on the last command). A 100 Hz log is written to `whole_body_mppi/outputs/go2_hw/` (`--log-dir`).

### Driving with the remote sticks (`--task teleop_hw`)

Once MPPI runs (`4` / L2 + Y), the sticks move the MPPI target pose and MPPI walks the robot
onto it (`teleop.py`). Directions are those of the OCS2 stack:

| Stick | Moves the target | Full tilt |
|---|---|---|
| left, up / down (`ly`) | forward / back | 0.3 m/s |
| left, left / right (`lx`) | left / right | 0.15 m/s |
| right, left / right (`rx`) | turn left / right | 0.6 rad/s |

- After every MPPI start the sticks are ignored until all are centred (the status line shows
  `CENTRE THE STICKS`), so a stick held while pressing L2 + Y does not move the robot.
- The target stays within 0.3 m and 0.6 rad of the robot, so it cannot run away. Released
  sticks leave the target where it is: the robot walks up to 0.3 m on and stops there.
- R2 moves the target to where the robot is now (estimated x, y and yaw), so the robot stops
  walking. The sticks are then ignored again until all are centred. Presses before the MPPI
  start, and R2 in the waypoint tasks, do nothing.
- Limits: `teleop:` in `configs/go2_hardware.yml`. The keyboard has no sticks or R2; SELECT, B
  and `1` still go passive at any time.

### Optimizer

Without a flag the MPPI config file decides (3 iterations with covariance annealing, the same
as `--dial-mpc`); the MPPI process logs which one runs. All share the rollout budget
(`n_samples` 30 per update). Go2 `teleop_hw` in MuJoCo with the true state (forward 3 s, turn
right 2 s, with stops), update time measured on the laptop alone:

| Flag | Update mean / p95 | Result |
|---|---|---|
| `--mppi` (1 iteration, no annealing) | 10.6 / 14.0 ms | follows, fastest |
| none, `--dial-mpc` | 12.5-14.0 / 15-20 ms | follows |
| `--cma-mppi` | 13.4 / 16.7 ms | follows, overshoots 0.1 m after the forward move |
| `--mpopi` | 14.3 / 18.2 ms | turns well, forward tracking slow (0.67 of 0.9 m) |
| `--mbd` | 11.6 / 14.1 ms | falls, also standing still (1.6 s): simulator only |

The runner refuses `--mbd` unless `--interface lo`.

Simulator: start `unitree_mujoco` with the Go2 scene on the loopback interface, then

```bash
source legged_mppi/scripts/setup_go2.bash --env-only
python legged_mppi/scripts/run_mppi_go2.py --interface lo --domain <its domain id> --task walk_straight_hw
# The domain must be the simulator's: domain_id in its config.yaml (1), or its -i option.
# --autostart (simulation only) stands up and starts MPPI by itself; --duration ends the run.
```

## What makes it go passive or back to stand

| Condition | Result |
|---|---|
| newest LowState older than 50 ms | passive |
| base tilt above 0.8 rad (MPPI) | passive |
| newest MPPI target older than 0.1 s | passive |
| two targets more than 0.5 rad apart on a joint | passive |
| first target more than 0.5 rad from the measured pose | stand |
| no target within 2 s after the MPPI start | stand |
| targets outside the joint limits | clamped |

All thresholds are in `configs/go2_hardware.yml`.

## Validation so far (no real-robot run yet)

- Unit tests without DDS: `tests/test_go2_hw_safety.py` (guard, state machine, remote),
  `tests/test_go2_hw_estimator.py` (filter vs MuJoCo ground truth: height < 3 mm, velocity RMSE
  < 3 cm/s while swaying), `tests/test_go2_hw_runtime.py` (settings, task frame, shared records,
  500 Hz loop, MPPI process loop, LowCmd/CRC when the SDK is installed), `tests/test_go2_model.py`.
- sim2sim with `unitree_mujoco` (C++, DDS on loopback), `--autostart`, ground truth from
  `rt/sportmodestate`, on an i7-12700H laptop running the simulator too:

| Task, foot friction in the simulator | Result | True travel | Estimate drift | Velocity RMSE x |
|---|---|---|---|---|
| `stand_hw` 25 s, 0.4 | stood, no fault | 0.57 m backwards | 0.56 m | 0.054 m/s |
| `walk_straight_hw` 40 s, 0.4 | "reached" 1 m | 0.37 m | 0.64 m | 0.052 m/s |
| `walk_straight_hw` 40 s, 0.8 | reached 1 m | 0.77 m | 0.20 m | 0.027 m/s |

  The `unitree_mujoco` Go2 feet have friction 0.4, the MPPI model 0.8: the stance feet slide, and
  leg odometry cannot see a sliding foot. With matching friction most of the drift is gone. Check
  the real floor before trusting positions; on a slippery floor expect the same.
- Timing in sim2sim: 500 Hz tick 0.9 ms median, 2.4 ms p99 (0.18 ms alone; the rest is CPU shared
  with the simulator and the DDS receive thread); MPPI update 12-18 ms, so every update overran
  the 10 ms period (about 60-70 Hz). Offline, without the simulator: 11.4 ms mean.

- Teleop (`teleop_hw`, scripted sticks written into LowState, no gamepad): 3 s forward, 2 s
  right, 2 s turn right, 2 s back, 3 s forward-left arc, with stops between. Every move went
  the commanded way and MPPI stayed engaged throughout. Ground truth with the simulator feet at
  friction 0.8: forward 0.69 m in 3 s, right 0.13 m, turn 49 deg, back 0.28 m; after each release
  the robot walked 0.1-0.2 m on to the target. At the simulator's default friction 0.4 the feet
  slide and the same moves covered about half the distance. In MuJoCo with the true state the
  MPPI follows 0.3 m/s forward, 0.12-0.15 m/s sideways, 0.15-0.25 m/s backward and 1 rad/s turning.
- R2 (scripted in the same way, friction 0.8): left stick forward, R2 pressed after 2 s with the
  stick still forward. The robot stopped at 0.30 m and stayed there while the stick stayed
  forward; after the stick was centred and pushed again it walked on to 0.59 m.

## Limits

- Flat ground only: waypoint tasks (`stand_hw`, `walk_straight_hw`, `walk_octagon_hw`) and the
  remote-driven `teleop_hw`.
  The estimator assumes every stance foot is at height 0.
- The gait and the warm start advance one 10 ms step per MPPI update. An update that takes longer
  than 10 ms (counted as an overrun in the status line) slows the gait down.
- No mocap: position drifts with the leg odometry, as with OCS2.
