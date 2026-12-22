# Go2 MPPI model

| File | Use |
|---|---|
| `go2_mppi.xml` | robot: floating base, 12 position actuators, foot sites `FR FL RR RL` |
| `go2_scene_mppi_pyr.xml` | MPPI rollout scene (pyramidal friction cone), `robots.GO2.model_path` |
| `go2_scene_mppi.xml` | simulation scene (elliptic cone), `robots.GO2.sim_path` |
| `go2_scene_mppi_pyr_big_box.xml` | task `big_box`: 0.35 m high box |
| `go2_scene_mppi_stairs.xml` | task `stairs`: ten 0.15 m steps |
| `go2_scene_mppi_pyr_climb_box_hw.xml` | task `climb_box_hw`: 0.2 m high box |
| `go2_scene_mppi_pyr_push_box_14in.xml` | tasks `push_box`, `push_box_hw`: 3.7 kg box |
| `go2_keyframes.xml` | start poses of the scenes without extra joints |
| `assets/*.stl` | meshes, converted with `convert_meshes.py` |

The obstacle and box scenes have the obstacles of their Go1 counterparts (`GO2_SCENES` in
`control/robots.py`, checked by `tests/test_go2_model.py`) and, as for Go1, serve as rollout and
simulation scene at once. They are for simulation only: the hardware runtime accepts flat-ground
tasks alone, because its estimator assumes a flat floor.

## Order

Joints in `qpos[7:19]`, actuators, gait reference rows and the Go2 motors (LowCmd/LowState index)
all use **FR, FL, RR, RL** x (hip, thigh, calf), `robots.JOINT_NAMES`. The bodies are declared in
that order too. (The upstream Unitree file declares FL, FR, RL, RR.)

## Sources and fitted values

- Geometry, joint limits, per-joint damping, armature and friction loss, foot sphere (0.022 m,
  soft `solimp`): `unitree_mujoco/unitree_robots/go2/go2.xml` (BSD-3, see `LICENSE`), with the
  joint parameters of a MuJoCo calibration against the real robot.
- Mass: 16.2 kg in total, as the hardware-fit planning model of the real Go2 profile
  (`go2_m16p20_dx+08mm.urdf`); the trunk inertial (7.915 kg) carries the fit.
- Actuators: position servos with kp 80, kd 3.5 (`robots.GO2`), the gains the hardware runtime
  sends with every target; force limits 23.7 Nm (hip, thigh) and 45.43 Nm (calf).
- Feet: friction 0.8. The `unitree_mujoco` scene uses 0.4; with 0.4 the robot slips under MPPI
  steps planned for 0.8 (see the hardware README).
- Keyframes: `home` (stand, z 0.28), `sit`, `tune`. They are not in `go2_mppi.xml`, because a
  keyframe must match the `nq` of the whole scene (26 with the push box).

Go2 thigh and calf lengths (0.213 m) equal Go1's, so the Go1 gait references are reused.

## Rest height

Under the stand load the soft feet sink: the rollout scene rests 11.4 mm below the geometric
height (base over the contact points), the simulation scene 23.7 mm. The hardware runtime maps the
estimated height onto the rollout scene with `task_frame.height_offset` in
`hardware/configs/go2_hardware.yml`; `tests/test_go2_hw_runtime.py` checks it against this model.
