"""Solver state shared by every method: rollouts, budget, warm start and dispatch.

The optimization itself lives in one module per method, registered in SOLVERS.
"""
import mujoco
import numpy as np

from whole_body_mppi.control.rollouts.mujoco import MujocoRollout
from whole_body_mppi.control.solvers import DEFAULT_MODE, SOLVERS
from whole_body_mppi.control.solvers.common import sample_counts


class MPPISolver:
    def __init__(self, model, params, *, initial_action, action_min, action_max):
        self.model = model
        self.params = params  # apply_mppi_mode restores YAML settings from it
        # Parameters shared by every solver
        self.temperature = params['lambda']
        self.horizon = params['horizon']
        self.n_samples = params['n_samples']
        self.n_iterations = params.get('n_iterations', 1)
        if not isinstance(self.n_iterations, int) or self.n_iterations < 1:
            raise ValueError('Invalid MPPI iteration or annealing parameters')
        self.noise_sigma = np.array(params['noise_sigma'])
        self.mppi_mode = None
        # Solver-specific parameters: beta_* (DIAL), cma_params, mpopi_params, mbd_params
        for module in SOLVERS.values():
            if hasattr(module, 'setup'):
                module.setup(self, params)
        self.num_workers = params['n_workers']

        # Initialize rollouts and sampling configurations
        self.h = params['dt']
        self.sample_type = params['sample_type']
        self.n_knots = params['n_knots']
        self.random_generator = np.random.default_rng(params["seed"])

        self.sampling_init = np.asarray(initial_action, dtype=float).copy()
        self.act_min = np.asarray(action_min, dtype=float).copy()
        self.act_max = np.asarray(action_max, dtype=float).copy()
        self.act_dim = len(self.sampling_init)
        self.rollout_backend = MujocoRollout(model, self.num_workers)
        self.rollout_func = self.rollout_backend.threaded_rollout
        self.state_rollouts = np.zeros(
            (self.n_samples, self.horizon,
             mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS.value)))
        self._rollout_storage = self.state_rollouts
        self.selected_trajectory = None
        self.reset_planner()

    def reset_planner(self):
        """Reset the warm start and every solver's adaptation state and diagnostics."""
        self.trajectory = np.zeros((self.horizon, self.act_dim))
        self.trajectory += self.sampling_init
        self.iteration_sample_counts = []
        for module in SOLVERS.values():
            if hasattr(module, 'reset'):
                module.reset(self)

    def optimize_actions(self, obs, evaluate_cost):
        """Run the selected solver on task-provided costs (no mode: DIAL-MPC from the YAML)."""
        return SOLVERS[self.mppi_mode or DEFAULT_MODE].optimize(self, obs, evaluate_cost)

    def commit_plan(self, actions):
        """Store the selected plan and advance the warm start by one step."""
        self.selected_trajectory = actions
        self.trajectory = np.roll(actions, shift=-1, axis=0)
        self.trajectory[-1] = actions[-1]
        return actions[0]

    def shutdown(self):
        backend = getattr(self, 'rollout_backend', None)
        if backend is not None:
            backend.shutdown()

    def set_params(self, horizon, lambda_, N):
        """
        Update MPPI parameters and reset controller.

        Args:
            horizon (int): Time horizon.
            lambda_ (float): Temperature parameter for MPPI.
            N (int): Number of samples for MPPI rollouts.
        """
        sample_counts(N, 1 if self.mppi_mode == 'mppi' else self.n_iterations)
        self.horizon = horizon
        self.temperature = lambda_
        self.n_samples = N

        # Reset state rollouts with updated dimensions
        self.state_rollouts = np.zeros(
            (self.n_samples, self.horizon, mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS.value))
        )

        self._rollout_storage = self.state_rollouts

        # Reset the planner to its initial state
        self.reset_planner()

    def __del__(self):
        self.shutdown()
