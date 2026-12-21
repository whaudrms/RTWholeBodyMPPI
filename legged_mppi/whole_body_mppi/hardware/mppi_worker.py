"""The MPPI process: reads the estimated state, writes joint targets at a fixed rate.

It runs in its own process so the MuJoCo rollout threads never hold the GIL of the
500 Hz loop. It only computes while the state machine is in MPPI mode; every new
engagement (session) fixes a new task frame and restarts the task from the measured pose.
In a pose tracking task (teleop_hw) the remote sticks move the target pose instead of a
waypoint list (teleop.StickTeleop).
"""
import logging
import os
import signal
import time
import traceback

import numpy as np

from whole_body_mppi.hardware.fsm import Mode
from whole_body_mppi.hardware.state import TaskFrame, observation, yaw_of
from whole_body_mppi.hardware.teleop import StickTeleop

LOG = logging.getLogger('go2_mppi')
STATE_MAX_AGE = 0.05  # [s] do not plan on an estimate older than this


def run_worker(task, mppi_mode, mppi_rate, height_offset, teleop_config, state, targets, status, stop):
    """Process entry point; state/targets/status are SharedRecords, stop a multiprocessing Event."""
    # Ctrl-C and Ctrl-Z reach the whole process group: the parent decides when this process stops.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)
    logging.basicConfig(level=logging.INFO, format='[mppi] %(message)s')
    agent = None
    try:
        from whole_body_mppi.control.solvers.options import apply_mppi_mode
        from whole_body_mppi.control.tasks.locomotion import LocomotionController
        agent = LocomotionController(task=task, robot='go2')
        apply_mppi_mode(agent, mppi_mode)
        _loop(agent, mppi_rate, height_offset, state, targets, status, stop, teleop_config)
    except Exception:
        status.write(failed=1.0)
        LOG.error('MPPI process stopped:\n%s', traceback.format_exc())
    finally:
        if agent is not None:
            agent.shutdown()


def _loop(agent, mppi_rate, height_offset, state, targets, status, stop, teleop_config=None):
    period = 1.0 / mppi_rate
    session, frame, sequence = 0, None, 0
    updates = overruns = 0
    teleop = None
    if getattr(agent, 'pose_tracking', False):
        if teleop_config is None:
            raise ValueError(f'task {agent.task} tracks a pose: it needs the teleop settings')
        teleop = StickTeleop(teleop_config)
    last_update = None
    resets = 0  # R2 presses already handled
    parent = os.getppid()
    status.write(ready=1.0)
    LOG.info('ready: task %s, %.0f Hz, optimizer %s, %d samples in %d iterations', agent.task, mppi_rate,
             getattr(agent, 'mppi_mode', None) or 'from the config (= dial-mpc)', getattr(agent, 'n_samples', 0),
             getattr(agent, 'n_iterations', 0))
    deadline = time.monotonic()
    while not stop.is_set():
        if os.getppid() != parent:  # the runner was killed without stopping this process
            LOG.error('the runner process is gone; stopping')
            break
        now = time.monotonic()
        current = state.read()
        if current['mode'] != Mode.MPPI or now - current['stamp'] > STATE_MAX_AGE:
            time.sleep(0.002)
            deadline = time.monotonic()
            continue

        new_session = int(current['session']) != session
        if new_session:
            session = int(current['session'])
            frame = TaskFrame.at_pose(current['position'], current['quat'], height_offset)
            agent.restart_task(initial_action=current['entry_q'])
            last_update = None
            if teleop is not None:
                LOG.info('session %d: task frame at (%.3f, %.3f), yaw %.3f; sticks move the target '
                         '(centre them first)', session, frame.origin[0], frame.origin[1], frame.yaw)
            else:
                LOG.info('session %d: task frame at (%.3f, %.3f), yaw %.3f; first goal %s', session,
                         frame.origin[0], frame.origin[1], frame.yaw, np.round(agent.body_ref[:3], 3))

        obs = observation(frame, current['position'], current['quat'], current['velocity'],
                          current['gyro'], current['q'], current['dq'])
        if teleop is not None:
            base_yaw = yaw_of(obs[3:7])
            if new_session:
                teleop.reset(obs[0], obs[1], base_yaw)
                resets = int(current['target_resets'])  # presses before this MPPI start do not count
            elif int(current['target_resets']) != resets:
                resets = int(current['target_resets'])
                teleop.reset(obs[0], obs[1], base_yaw)  # also waits for centred sticks again
                position = frame.planar_pose_to_odometry(obs[0], obs[1], base_yaw)
                LOG.info('R2: target moved to the robot at (%.2f, %.2f), yaw %.0f deg; centre the sticks to drive',
                         position[0], position[1], np.degrees(position[2]))
            target = teleop.step(0.0 if last_update is None else now - last_update,
                                 current['sticks'], obs[:2], base_yaw)
            agent.set_goal_pose(target[0], target[1], target[2], teleop.velocity)
            status.write(target=frame.planar_pose_to_odometry(*target), sticks_armed=float(teleop.armed))
        # Goal progression as in the simulator and the Go1 hardware runner.
        elif np.linalg.norm(agent.body_ref[:3] - obs[:3]) < agent.goal_thresh[agent.goal_index]:
            agent.next_goal()
        last_update = now

        start = time.monotonic()
        action = np.asarray(agent.update(obs), dtype=float)
        elapsed = time.monotonic() - start
        updates += 1
        if action.shape == (12,) and np.isfinite(action).all():
            sequence += 1
            targets.write(stamp=time.monotonic(), sequence=sequence, session=session, q=action)
        else:
            LOG.error('non-finite or misshaped MPPI action, not sent: %s', action)

        deadline += period
        now = time.monotonic()
        if now > deadline:
            overruns += 1
            deadline = now  # Do not try to catch up with a burst of updates.
        status.write(update_ms=elapsed * 1e3, updates=updates, overruns=overruns,
                     goal_index=agent.goal_index, task_success=float(agent.task_success))
        time.sleep(max(0.0, deadline - time.monotonic()))
