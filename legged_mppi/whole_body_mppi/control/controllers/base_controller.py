"""Quadruped task integration: model configuration and shared plan evaluation."""
from pathlib import Path

import mujoco
import numpy as np
import yaml

from whole_body_mppi.control.robots import get_robot
from whole_body_mppi.control.solvers.base import MPPISolver

# As in the original: task config_path values are relative to this directory
# (configs/*.yml), model and scene paths to the package root (models/...).
BASE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = BASE_DIR.parents[1]
GAIT_DIR = BASE_DIR.parent / 'gait_scheduler/gaits'


class BaseMPPI(MPPISolver):
    base_qpos_start = 0  # index of the robot base position in qpos (after any other free bodies)

    def __init__(self, model_path, config_path, *, robot='go1'):
        with open(config_path, encoding='utf-8') as stream:
            self.params = yaml.safe_load(stream)
        model = mujoco.MjModel.from_xml_path(str(model_path))
        model.opt.timestep = self.params['dt']
        model.opt.enableflags = 1
        model.opt.o_solref = np.array(self.params['o_solref'])
        legs = get_robot(robot)
        super().__init__(
            model, self.params,
            initial_action=list(legs.initial_action),
            action_min=list(legs.action_min),
            action_max=list(legs.action_max))
        self.cost_func = self.calculate_total_cost

    def goal_reached(self, position):
        """Whether to call next_goal, given the robot base position."""
        # A finished box push is one past the last goal.
        goal = min(self.goal_index, len(self.goal_thresh) - 1)
        return np.linalg.norm(np.asarray(self.body_ref[:3]) - position) < self.goal_thresh[goal]

    def task_cost(self, states, actions):
        """Interpret rollout state layout and evaluate the task objective."""
        raise NotImplementedError

    def solve_task(self, obs):
        actions = self.optimize_actions(
            obs, lambda actions: self.task_cost(self.state_rollouts, actions))
        self.gait_scheduler.roll()
        return self.commit_plan(actions)

    def eval_best_trajectory(self):
        if self.obs is None or self.selected_trajectory is None:
            return None
        states = np.zeros((1, self.horizon,
                           mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS.value)))
        actions = self.selected_trajectory[None]
        initial_state = np.array([np.concatenate([[0], self.obs])])
        self.rollout_func(states, actions, initial_state,
                          num_workers=self.num_workers, nstep=self.horizon)
        return self.task_cost(states, actions)[0]
