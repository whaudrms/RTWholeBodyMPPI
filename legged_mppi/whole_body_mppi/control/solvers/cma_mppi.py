"""CMA-MPPI: MPPI with a learned diagonal covariance per knot and action axis.

The CMA Evolution Strategy: A Tutorial
https://arxiv.org/pdf/1604.00772

Sampling : warm start + N(0, covariance) at the knots (cubic) or every step (normal)
Weights  : exp(-(c - c_min) / (lambda * std(c))), optionally over the elites only;
           lambda: `cma_mppi: lambda` or, unset, the top-level lambda
Update   : weighted mean; covariance <- (1 - rate) * covariance + rate * weighted variance
Keeps    : the warm-start plan and the covariance, shifted by one control step
Budget   : n_samples split over n_iterations
"""
import numpy as np
from whole_body_mppi.control.solvers.common import (
    best_indices, check_lambda, exp_weights, finite_costs, knot_indices,
    knots_to_actions, rollout_batches, rollout_costs, solver_lambda)

NAME = 'cma-mppi'
HELP = 'Use adaptive diagonal covariance MPPI.'
DEFAULTS = {'covariance_learning_rate': 0.5, 'sigma_min': 0.05, 'sigma_max': 3.0,
            'elite_ratio': 0.0, 'reward_normalization': True,
            'lambda': None}  # None: the top-level lambda


def setup(agent, params):
    """YAML section `cma_mppi:` overrides DEFAULTS."""
    agent.cma_params = {**DEFAULTS, **(params.get('cma_mppi') or {})}
    c = agent.cma_params
    if (not np.isfinite([c['covariance_learning_rate'], c['sigma_min'],
                         c['sigma_max'], c['elite_ratio']]).all()
            or not 0 < c['covariance_learning_rate'] <= 1
            or not 0 < c['sigma_min'] <= c['sigma_max']
            or not 0 <= c['elite_ratio'] <= 1):
        raise ValueError('Invalid CMA-MPPI covariance or elite parameters')
    check_lambda(c, 'CMA-MPPI')


def reset(agent):
    agent.cma_covariance = None
    agent.cma_covariance_history = []


def optimize(agent, obs, evaluate_cost):
    indices = knot_indices(agent, 'CMA')
    p = agent.cma_params
    lambda_ = solver_lambda(agent, p)
    rate, lower, upper = p['covariance_learning_rate'], p['sigma_min'], p['sigma_max']
    base = np.broadcast_to(np.clip(agent.noise_sigma, lower, upper)**2,
                           (len(indices), agent.act_dim)).copy()
    if agent.cma_covariance is None or agent.cma_covariance.shape != base.shape:
        agent.cma_covariance = base.copy()
    covariance = agent.cma_covariance.copy()
    agent.iteration_best_costs = []
    agent.cma_covariance_history = []
    for count, initial_state in rollout_batches(agent, obs):
        knots = agent.trajectory[indices] + agent.random_generator.normal(
            size=(count, len(indices), agent.act_dim)) * np.sqrt(covariance)
        knots = np.clip(knots, agent.act_min, agent.act_max)
        actions = knots_to_actions(agent, indices, knots)
        costs = rollout_costs(agent, actions, initial_state, evaluate_cost)
        finite = finite_costs(costs, 'CMA-MPPI')
        agent.iteration_best_costs.append(float(costs[finite].min()))
        scale = max(float(np.std(costs[finite])), 1e-10) if p['reward_normalization'] else 1.0
        if p['elite_ratio']:
            elites = best_indices(costs, finite, max(1, int(count * p['elite_ratio'])))
            finite = np.zeros(count, dtype=bool)
            finite[elites] = True
        agent.exp_weights = exp_weights(costs, lambda_ * scale, finite)
        agent.trajectory = np.clip(np.einsum('n,nhj->hj', agent.exp_weights, actions),
                                   agent.act_min, agent.act_max)
        mean = agent.trajectory[indices]
        variance = np.einsum('n,nkj->kj', agent.exp_weights, (actions[:, indices] - mean)**2)
        covariance = np.clip((1-rate)*covariance + rate*variance, lower**2, upper**2)
        agent.cma_covariance_history.append(covariance.copy())
    # Shift variance by ONE control step, not by one knot. Interpolate variance
    # onto the shifted knot times; restore the new tail to base variance.
    shifted = np.empty_like(covariance)
    for joint in range(agent.act_dim):
        shifted[:, joint] = np.interp(indices + 1, indices, covariance[:, joint])
    shifted[-1] = base[-1]
    agent.cma_covariance = shifted
    return agent.trajectory
