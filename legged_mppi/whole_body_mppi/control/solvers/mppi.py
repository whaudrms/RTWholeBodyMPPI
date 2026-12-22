"""MPPI: one batch of Gaussian perturbations of the warm start, exponentially weighted.

Real-Time Whole-Body Control of Legged Robots with Model-Predictive Path Integral Control
https://arxiv.org/abs/2409.10469

Sampling : warm start + N(0, noise_sigma^2) at the knots (cubic) or every step (normal)
Weights  : exp(-(c - c_min) / (lambda * (c_max - c_min)))
Update   : weighted mean of the candidate plans
Keeps    : the warm-start plan only
Budget   : all n_samples in one batch
"""
import numpy as np
from whole_body_mppi.control.solvers.common import (
    knot_indices, knots_to_actions, rollout_batches, rollout_costs)

NAME = 'mppi'
HELP = 'Use one iteration without covariance annealing.'


def configure(agent):
    """Spend the whole budget in one batch and switch off DIAL annealing."""
    agent.n_iterations = 1
    agent.beta_iteration = np.inf
    agent.beta_horizon = np.inf


def gaussian_noise(agent, size, iteration):
    return agent.random_generator.normal(size=size) * agent.noise_sigma


def iterate(agent, obs, evaluate_cost, noise, label):
    """Iterative MPPI: each batch samples around the previous batch's weighted mean.

    noise(agent, (count, knots, act_dim), iteration) perturbs the warm-start knots.
    """
    indices = knot_indices(agent, label)
    agent.iteration_best_costs = []
    for iteration, (count, initial_state) in enumerate(rollout_batches(agent, obs)):
        knots = agent.trajectory[indices] + noise(
            agent, (count, len(indices), agent.act_dim), iteration)
        actions = knots_to_actions(agent, indices, knots)
        costs = rollout_costs(agent, actions, initial_state, evaluate_cost)
        min_cost = np.min(costs)
        max_cost = np.max(costs)
        agent.iteration_best_costs.append(float(min_cost))
        span = max(max_cost - min_cost, 1e-12)
        agent.exp_weights = np.exp(
            -1 / agent.temperature * ((costs - min_cost) / span))
        weighted_actions = np.sum(
            agent.exp_weights.reshape(count, 1, 1) * actions, axis=0)
        agent.trajectory = np.clip(
            weighted_actions / (np.sum(agent.exp_weights) + 1e-10),
            agent.act_min, agent.act_max)
    return agent.trajectory


def optimize(agent, obs, evaluate_cost):
    return iterate(agent, obs, evaluate_cost, gaussian_noise, 'MPPI')
