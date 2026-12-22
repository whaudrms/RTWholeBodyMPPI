"""Run gait MPPI on a Unitree Go2 (or the unitree_mujoco simulator) over unitree_sdk2 DDS.

Two processes: this one runs the 500 Hz loop (LowState, state estimator, state machine,
LowCmd, operator input); a child process runs MPPI at 100 Hz on the estimated state.

Operator commands (keyboard / Unitree remote):
    2 / L2+A      stand up from lying (passive)
    4 / L2+Y      start MPPI once standing
    1, space / SELECT, B   passive: kp 0, joint damping (the robot lies down slowly)
    q             passive, then quit
Task teleop_hw: once in MPPI, the remote sticks move the target (left: forward/back and
sideways, right: yaw); centre them first after each MPPI start. R2 moves the target to the
robot's current pose (the robot stops); centre the sticks again to drive on.

Optimizer: the MPPI config file's (iterations with covariance annealing, = --dial-mpc) unless
one of --mppi, --dial-mpc, --cma-mppi, --mpopi, --mbd (simulator only) is given.

Real robot (support the body, the official controller is released):
    python scripts/run_mppi_go2.py --interface enp52s0 --task stand_hw --release-official-mode
Simulator (unitree_mujoco on domain 1, interface lo):
    python scripts/run_mppi_go2.py --interface lo --domain 1 --task stand_hw
"""
import argparse
import logging
import multiprocessing as mp
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from whole_body_mppi.control.robots import GO2, flat_ground_tasks  # noqa: E402
from whole_body_mppi.control.solvers.options import add_mppi_mode_arguments  # noqa: E402
from whole_body_mppi.control.controllers.base_controller import PACKAGE_ROOT  # noqa: E402
from whole_body_mppi.utils.tasks import TASKS  # noqa: E402
from whole_body_mppi.hardware.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from whole_body_mppi.hardware.fsm import Command, Mode, MotorCommand  # noqa: E402
from whole_body_mppi.hardware.mppi_worker import run_worker  # noqa: E402
from whole_body_mppi.hardware.runtime import (KeyboardCommands, LowLevelLoop, Recorder,  # noqa: E402
                                              mode_name, wait_for_first_state)
from whole_body_mppi.hardware.shared import (STATE_FIELDS, STATUS_FIELDS, TARGET_FIELDS,  # noqa: E402
                                             SharedRecord)

LOG = logging.getLogger('go2_hw')
SHUTDOWN_DAMPING_TIME = 0.5  # [s] damping commands sent before exiting
# Optimizers that made Go2 fall in MuJoCo with the true state (see hardware/README.md).
SIMULATION_ONLY_MODES = {'mbd': 'with its default settings it made Go2 fall in MuJoCo, standing still within 1.6 s'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--interface', required=True,
                        help='Ethernet interface to the robot (e.g. enp52s0), or lo for unitree_mujoco')
    parser.add_argument('--domain', type=int, default=None,
                        help='DDS domain: the robot uses 0 (default on Ethernet); unitree_mujoco its config value')
    parser.add_argument('--task', default='stand_hw', choices=flat_ground_tasks(TASKS))
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH), help='runtime settings (YAML)')
    parser.add_argument('--release-official-mode', action='store_true',
                        help='release the official locomotion controller first (support the body!)')
    parser.add_argument('--log-dir', default=str(PACKAGE_ROOT / 'outputs' / 'go2_hw'),
                        help='where the run log (.npz, 100 Hz) is written; empty string: no log')
    parser.add_argument('--autostart', action='store_true',
                        help='simulation only (--interface lo): stand up, then start MPPI without operator input')
    parser.add_argument('--duration', type=float, default=None,
                        help='go passive and quit after this many seconds (e.g. for simulation runs)')
    add_mppi_mode_arguments(parser)
    args = parser.parse_args()
    if args.domain is None:
        if args.interface == 'lo':
            parser.error('--interface lo needs --domain (the unitree_mujoco config value)')
        args.domain = 0
    if args.autostart and args.interface != 'lo':
        parser.error('--autostart is only allowed with the simulator (--interface lo)')
    if args.mppi_mode in SIMULATION_ONLY_MODES and args.interface != 'lo':
        parser.error(f'--{args.mppi_mode} is only allowed with the simulator (--interface lo): '
                     f'{SIMULATION_ONLY_MODES[args.mppi_mode]}')
    if args.duration is not None and args.duration <= 0:
        parser.error('--duration must be positive')
    return args


def start_mppi_process(ctx, args, config, records, stop):
    # Daemon: if this process exits by any path, multiprocessing terminates the worker instead of
    # waiting for it (the worker ignores Ctrl-C, so waiting would hang the exit).
    process = ctx.Process(target=run_worker, name='go2_mppi', daemon=True, args=(
        args.task, args.mppi_mode, config.mppi_rate, config.height_offset, config.teleop,
        records['state'], records['targets'], records['status'], stop))
    process.start()
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        status = records['status'].read()
        if status['ready']:
            return process
        if status['failed'] or not process.is_alive():
            raise RuntimeError('the MPPI process failed while starting (see its log above)')
        time.sleep(0.05)
    raise RuntimeError('the MPPI process did not become ready within 120 s')


def run(args, config):
    from whole_body_mppi.hardware import unitree_io

    ctx = mp.get_context('spawn')
    stop = ctx.Event()
    records = {'state': SharedRecord(ctx, STATE_FIELDS), 'targets': SharedRecord(ctx, TARGET_FIELDS),
               'status': SharedRecord(ctx, STATUS_FIELDS)}
    # Ctrl-Z would freeze the 500 Hz loop while the motors keep the last command. Set before the
    # worker starts so it inherits it too.
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)

    worker = io = keyboard = recorder = loop = None
    first_state = False
    try:
        LOG.info('starting the MPPI process (task %s)', args.task)
        worker = start_mppi_process(ctx, args, config, records, stop)
        LOG.info('DDS: domain %d, interface %s', args.domain, args.interface)
        unitree_io.initialize_dds(args.domain, args.interface)
        if args.interface != 'lo':
            mode = unitree_io.official_mode(release=args.release_official_mode)
            if mode:
                raise RuntimeError(f'the official controller "{mode}" is active; support the robot and '
                                   'rerun with --release-official-mode')
            LOG.info('official controller released')
        io = unitree_io.UnitreeLowLevelIO()
        if not wait_for_first_state(io, config.first_state_timeout):
            raise RuntimeError(f'no LowState within {config.first_state_timeout:.1f} s; nothing was sent')
        first_state = True
        loop = LowLevelLoop(config, io, PACKAGE_ROOT / GO2.sim_path, records['state'], records['targets'])
        if args.log_dir:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            recorder = Recorder(Path(args.log_dir) / f'go2_{args.task}_{stamp}.npz',
                                every=round(config.control_rate / 100.0))
        keyboard = KeyboardCommands().start()
        print('keys: 2 stand | 4 MPPI | 1/space passive | q quit   (remote: L2+A, L2+Y, SELECT/B)', flush=True)
        _control_loop(args, config, loop, keyboard, recorder, records, worker)
    finally:
        # A second Ctrl-C must not cut this short: it would skip the damping, leave the terminal
        # without echo and leave the MPPI process running.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if keyboard is not None:
            keyboard.stop()
        if io is not None and first_state:
            print('stopping: passive damping for %.1f s (Ctrl-C is ignored until done)' % SHUTDOWN_DAMPING_TIME,
                  flush=True)
            _send_damping(io, config)
        stop.set()
        if worker is not None:
            worker.join(timeout=3.0)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1.0)
        if io is not None:
            io.close()
        if recorder is not None:
            path = recorder.save()
            if path is not None:
                LOG.info('log: %s', path)


def _control_loop(args, config, loop, keyboard, recorder, records, worker):
    period = 1.0 / config.control_rate
    start = time.monotonic()
    deadline = start
    next_status = start + 1.0
    late = ticks = 0
    autostart = 'stand' if args.autostart else None
    teleop = TASKS[args.task].get('tracking_mode') == 'pose'
    mppi_failed_reported = False
    while not keyboard.quit.is_set():
        now = time.monotonic()
        if args.duration is not None and now - start > args.duration:
            LOG.info('duration reached')
            break
        while not keyboard.commands.empty():
            loop.fsm.request(keyboard.commands.get_nowait())
        if autostart == 'stand' and loop.state_fresh:
            loop.fsm.request(Command.STAND)
            autostart = 'mppi'
        elif autostart == 'mppi' and loop.fsm.stand_ready:
            loop.fsm.request(Command.MPPI)
            autostart = None

        command = loop.tick(now)
        tick_ms = (time.monotonic() - now) * 1e3
        ticks += 1
        if recorder is not None:
            recorder.add(now, loop, command, records['targets'].read()['sequence'], tick_ms)

        if now >= next_status:
            next_status += 1.0
            status = records['status'].read()
            if status['failed'] and not mppi_failed_reported:
                LOG.error('the MPPI process failed; MPPI cannot be started again in this run')
                mppi_failed_reported = True
            position = loop.estimate.position if loop.estimate is not None else np.full(3, np.nan)
            if teleop and loop.fsm.mode == Mode.MPPI:
                target = status['target']
                progress = (f'target ({target[0]:+.2f},{target[1]:+.2f},{np.degrees(target[2]):+4.0f}deg)'
                            + ('' if status['sticks_armed'] else ' CENTRE THE STICKS'))
            else:
                progress = f'goal {int(status["goal_index"])}{" done" if status["task_success"] else ""}'
            print(f'[{now - start:7.1f}s] {mode_name(loop.fsm.mode):7s} state={"ok" if loop.state_fresh else "STALE"} '
                  f'base=({position[0]:+.2f},{position[1]:+.2f},{position[2]:.3f}) '
                  f'mppi {status["update_ms"]:.1f} ms, overruns {int(status["overruns"])}/{int(status["updates"])}, '
                  f'{progress} | loop late {late}/{ticks}', flush=True)
        if not worker.is_alive() and loop.fsm.mode == Mode.MPPI:
            LOG.error('the MPPI process exited')

        deadline += period
        now = time.monotonic()
        if now > deadline:
            late += 1
            deadline = now
        else:
            time.sleep(deadline - now)


def _send_damping(io, config):
    command = MotorCommand.damping(config.passive_kd)
    end = time.monotonic() + SHUTDOWN_DAMPING_TIME
    while time.monotonic() < end:
        io.write(command)
        time.sleep(1.0 / config.control_rate)
    LOG.info('sent passive damping; stopped')


def main():
    logging.basicConfig(level=logging.INFO, format='[go2] %(message)s')
    args = parse_args()
    config = load_config(args.config)
    try:
        run(args, config)
    except KeyboardInterrupt:
        LOG.info('interrupted')
    except Exception as error:  # Report and exit non-zero; run() already sent damping.
        LOG.error('%s', error)
        sys.exit(1)


if __name__ == '__main__':
    main()
