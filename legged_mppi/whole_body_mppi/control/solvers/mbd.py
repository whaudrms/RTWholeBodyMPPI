"""MBD: model-based diffusion over the warm-start knots, in noise_sigma units.

Model-Based Diffusion for Trajectory Optimization
https://arxiv.org/pdf/2407.01573

Sampling : stage i draws latent / sqrt(abar_i) + sqrt(1/abar_i - 1) * N(0, 1);
           candidate 0 is the stage proposal
Weights  : exp(-(c - c_min) / lambda);
           lambda: `mbd: lambda` (cost units) or, unset, the top-level lambda
Update   : Monte Carlo score from the weighted candidates, one reverse diffusion step
Keeps    : the warm-start plan only (the forward diffusion restarts every cycle)
Budget   : n_samples split over the reverse stages (n_iterations)
"""
import numpy as np
from whole_body_mppi.control.solvers.common import (
    check_lambda, exp_weights, finite_costs, knot_indices, knots_to_actions,
    positive_sigma, rollout_batches, rollout_costs, solver_lambda)

NAME = 'mbd'
HELP = 'Use model-based diffusion and Monte Carlo score ascent.'
DEFAULTS = {'alpha_bar_first': 0.98, 'alpha_bar_last': 0.2,
            'lambda': None}  # None: the top-level lambda


def setup(agent, params):
    """YAML section `mbd:` overrides DEFAULTS."""
    agent.mbd_params = {**DEFAULTS, **(params.get('mbd') or {})}
    diffusion_schedule(agent.n_iterations, agent.mbd_params['alpha_bar_first'],
                       agent.mbd_params['alpha_bar_last'])
    check_lambda(agent.mbd_params, 'MBD')


def reset(agent):
    agent.mbd_alpha_bars = None
    agent.mbd_alphas = None
    agent.mbd_forward_trace = None
    agent.mbd_backward_trace = None
    agent.mbd_score_trace = None
    agent.mbd_final_actions = None
    agent.mbd_final_costs = None


def diffusion_schedule(iterations, first, last):
    if iterations < 1 or not np.isfinite([first, last]).all() or not 0 < last <= first < 1:
        raise ValueError('MBD requires iterations >= 1 and 0 < alpha_bar_last <= alpha_bar_first < 1')
    levels = np.geomspace(first, last, iterations) if iterations > 1 else np.array([last])
    bars = np.r_[1., levels]
    return bars, bars[1:] / bars[:-1]


def forward_process(clean, alphas, noise):
    """Return normalized Y0..YN without evaluating dynamics."""
    if np.shape(noise) != (len(alphas), *clean.shape):
        raise ValueError('MBD forward noise must have shape (iterations, *clean.shape)')
    trace = [clean.copy()]
    for alpha, epsilon in zip(alphas, noise):
        trace.append(np.sqrt(alpha) * trace[-1] + np.sqrt(1-alpha) * epsilon)
    return np.asarray(trace)


def estimate_score(latent, weighted_clean, alpha_bar):
    return (np.sqrt(alpha_bar) * weighted_clean - latent) / (1-alpha_bar)


def reverse_step(latent, score, alpha, alpha_bar):
    return (latent + (1-alpha_bar) * score) / np.sqrt(alpha)


def optimize(agent, obs, evaluate_cost):
    indices = knot_indices(agent, 'MBD')
    sigma = positive_sigma(agent, 'MBD')
    if agent.n_samples < 2:
        raise ValueError('MBD requires at least two samples per reverse stage')
    p = agent.mbd_params
    lambda_ = solver_lambda(agent, p)
    bars, alphas = diffusion_schedule(agent.n_iterations, p['alpha_bar_first'], p['alpha_bar_last'])
    agent.mbd_alpha_bars, agent.mbd_alphas = bars, alphas
    center = (agent.act_min + agent.act_max) / 2
    clean = (agent.trajectory[indices] - center) / sigma
    noise = agent.random_generator.normal(size=(agent.n_iterations, *clean.shape))
    agent.mbd_forward_trace = forward_process(clean, alphas, noise)
    latent = agent.mbd_forward_trace[-1].copy()
    backward, scores = [latent.copy()], []
    agent.iteration_best_costs = []
    for iteration, (count, initial_state) in enumerate(rollout_batches(agent, obs)):
        stage = agent.n_iterations - iteration
        abar, alpha = bars[stage], alphas[stage-1]
        proposal = latent / np.sqrt(abar)
        raw = proposal + np.sqrt(1/abar-1) * agent.random_generator.normal(
            size=(count, len(indices), agent.act_dim))
        raw[0] = proposal
        knots = np.clip(center + sigma * raw, agent.act_min, agent.act_max)
        actions = knots_to_actions(agent, indices, knots)
        costs = rollout_costs(agent, actions, initial_state, evaluate_cost)
        finite = finite_costs(costs, 'MBD')
        weights = exp_weights(costs, lambda_, finite)
        agent.iteration_best_costs.append(float(costs[finite].min()))
        candidates = (actions[:, indices] - center) / sigma
        weighted_clean = np.einsum('n,nkj->kj', weights, candidates)
        score = estimate_score(latent, weighted_clean, abar)
        latent = reverse_step(latent, score, alpha, abar)
        scores.append(score.copy())
        backward.append(latent.copy())
    agent.mbd_backward_trace = np.asarray(backward)
    agent.mbd_score_trace = np.asarray(scores)
    agent.exp_weights = weights
    agent.mbd_final_actions, agent.mbd_final_costs = actions.copy(), costs.copy()
    final_knots = np.clip(center + sigma * latent, agent.act_min, agent.act_max)
    agent.trajectory = knots_to_actions(agent, indices, final_knots)
    return agent.trajectory
