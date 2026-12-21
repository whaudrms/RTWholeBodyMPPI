"""Run gait-based locomotion tasks with Go1 and Go2."""
import argparse
from pathlib import Path
import sys

# Also support running directly from a source checkout without pip install -e.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whole_body_mppi.interface.simulator import Simulator
from whole_body_mppi.control.tasks.locomotion import LocomotionController
from whole_body_mppi.control.tasks.base import PACKAGE_ROOT
from whole_body_mppi.control.tasks.definitions import TASKS, get_task
from whole_body_mppi.control.robots import flat_ground_tasks, resolve_task_paths
from whole_body_mppi.control.solvers.options import add_mppi_mode_arguments, apply_mppi_mode

VALID_TASKS = ['walk_straight_cmd_vel', 'stairs', 'stand', 'walk_octagon', 'walk_straight', 'big_box',
               'walk_octagon_hw', 'walk_straight_hw', 'stand_hw', 'climb_box_hw']


def main(task, mppi_mode=None, robot='go1', *, headless=False, steps=2000, plot=True, initial_key='home'):
    """steps counts 10 ms control periods for either robot."""
    task_data = get_task(task)
    _, sim_path = resolve_task_paths(task, task_data, robot)
    agent = LocomotionController(task=task, robot=robot)
    try:
        apply_mppi_mode(agent, mppi_mode)
        simulator = Simulator(
            agent=agent, viewer=not headless, T=steps + 1,
            dt=0.01, timeconst=0.02, dampingratio=1.0,
            model_path=PACKAGE_ROOT / sim_path, ctrl_rate=100,
            robot=robot, initial_key=initial_key)
        simulator.run()
        print(f'robot={robot}, mode={agent.mppi_mode or "configured"}, '
              f't={simulator.data.time:.2f}s, base={simulator.data.qpos[:3]}, '
              f'goal={agent.goal_index}, warnings={simulator.data.warning.number.sum()}')
        if plot:
            simulator.plot_trajectory()
        return simulator
    finally:
        agent.shutdown()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=('go1', 'go2'), default='go1',
                        help='go2: Unitree Go2, flat-ground locomotion tasks only.')
    parser.add_argument('--task', required=True, choices=VALID_TASKS)
    parser.add_argument('--headless', action='store_true', help='Disable interactive windows; cmd_vel tracking PNG is still saved.')
    parser.add_argument('--no-plot', action='store_true', help='Disable interactive trajectory plots; cmd_vel tracking PNG is still saved.')
    parser.add_argument('--initial-key', choices=('home', 'sit', 'tune'), default='home',
                        help='Start pose keyframe (default: standing home).')
    parser.add_argument('--steps', type=int, default=2000, help='Number of 10 ms control periods (default: 2000).')
    add_mppi_mode_arguments(parser)
    args = parser.parse_args()
    task_data = get_task(args.task)
    if args.robot == 'go2' and args.task not in flat_ground_tasks(TASKS):
        parser.error(f'{args.task} is not available for go2; choose from {flat_ground_tasks(TASKS)}')
    if task_data.get('required_robot') and args.robot != task_data['required_robot']:
        parser.error(f'{args.task} requires --robot {task_data["required_robot"]}')
    if args.steps < 1:
        parser.error('--steps must be positive')
    return args


if __name__ == '__main__':
    args = parse_args()
    main(args.task, args.mppi_mode, args.robot, headless=args.headless, steps=args.steps,
         plot=not (args.headless or args.no_plot), initial_key=args.initial_key)
