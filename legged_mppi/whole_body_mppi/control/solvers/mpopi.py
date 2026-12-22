"""MPOPI: elite proposal adaptation, then one MPPI-weighted batch.

Control of Legged Robots using Model Predictive Optimized Path Integral
https://arxiv.org/pdf/2508.11917

Sampling : proposal + noise_sigma * N(0, covariance); the covariance couples the action
           axes at each knot/step, not different time points; candidate 0 is the proposal
Weights  : log-rank over the elites (adaptation), exp(-(c - c_min) / lambda) (final
           batch); lambda: `mpopi: lambda` (cost units) or, unset, the top-level lambda
Update   : earlier batches move the proposal and covariance towards the elites;
           the plan is the weighted mean of the final batch alone
Keeps    : the warm-start plan only (the covariance restarts from identity every cycle)
Budget   : n_samples split over n_iterations
"""
import numpy as np
from whole_body_mppi.control.solvers.common import (
    best_indices, check_lambda, exp_weights, finite_costs, knot_indices,
    knots_to_actions, positive_sigma, rollout_batches, rollout_costs, solver_lambda)

NAME = 'mpopi'
HELP = 'Use elite full-covariance proposal adaptation and MPPI.'
DEFAULTS = {'elite_fraction': 0.2, 'learning_rate': 0.5, 'covariance_floor': 1e-3,
            'lambda': None}  # None: the top-level lambda


def setup(agent, params):
    """YAML section `mpopi:` overrides DEFAULTS."""
    agent.mpopi_params = {**DEFAULTS, **(params.get('mpopi') or {})}
    p = agent.mpopi_params
    if (not np.isfinite([p['elite_fraction'], p['learning_rate'], p['covariance_floor']]).all()
            or not 0 < p['elite_fraction'] <= 1
            or not 0 <= p['learning_rate'] <= 1
            or not 0 < p['covariance_floor'] <= 1):
        raise ValueError('Invalid MPOPI elite or covariance parameters')
    check_lambda(p, 'MPOPI')


def reset(agent):
    agent.mpopi_covariance_history = []
    agent.mpopi_proposal_history = []
    agent.mpopi_final_actions = None
    agent.mpopi_final_costs = None


def normalized_rank_weights(count):
    ranks = np.arange(1, count + 1, dtype=float)
    weights = np.log((count + 1) / ranks)
    return weights / weights.sum()


def adapt_proposal(mean, covariance, elites, weights, rate, floor):
    """Update normalized covariance around the OLD proposal mean."""
    displacement = elites - mean
    moment = np.einsum('n,nku,nkv->kuv', weights, displacement, displacement)
    updated = (1 - rate) * covariance + rate * moment
    updated = 0.5 * (updated + updated.swapaxes(-1, -2))
    values, vectors = np.linalg.eigh(updated)
    values = np.maximum(values, floor)
    updated = np.einsum('kui,ki,kvi->kuv', vectors, values, vectors)
    mean = (1 - rate) * mean + rate * np.einsum('n,nku->ku', weights, elites)
    return mean, updated


def optimize(agent, obs, evaluate_cost):
    indices = knot_indices(agent, 'MPOPI')
    sigma = positive_sigma(agent, 'MPOPI')
    if agent.n_samples < 2:
        raise ValueError('MPOPI requires at least two samples per iteration')
    p = agent.mpopi_params
    lambda_ = solver_lambda(agent, p)
    proposal = agent.trajectory[indices].copy()
    # Reinitialize at every MPC cycle, unlike persistent CMA covariance.
    covariance = np.broadcast_to(np.eye(agent.act_dim),
                                  (len(indices), agent.act_dim, agent.act_dim)).copy()
    agent.iteration_best_costs = []
    agent.mpopi_covariance_history = []
    agent.mpopi_proposal_history = []
    for iteration, (count, initial_state) in enumerate(rollout_batches(agent, obs)):
        agent.mpopi_covariance_history.append(covariance.copy())
        agent.mpopi_proposal_history.append(proposal.copy())
        gaussian = agent.random_generator.normal(
            size=(count, len(indices), agent.act_dim))
        noise = np.einsum('kuv,nkv->nku', np.linalg.cholesky(covariance), gaussian) * sigma
        noise[0] = 0.0  # Include the current proposal as the nominal candidate.
        knots = np.clip(proposal + noise, agent.act_min, agent.act_max)
        actions = knots_to_actions(agent, indices, knots)
        costs = rollout_costs(agent, actions, initial_state, evaluate_cost)
        finite = finite_costs(costs, 'MPOPI')
        weights = exp_weights(costs, lambda_, finite)
        agent.iteration_best_costs.append(float(costs[finite].min()))
        if iteration < agent.n_iterations - 1:
            elite_count = max(1, int(np.ceil(p['elite_fraction'] * count)))
            elites = best_indices(costs, finite, elite_count)
            proposal, covariance = adapt_proposal(
                proposal / sigma, covariance, actions[elites][:, indices] / sigma,
                normalized_rank_weights(len(elites)), p['learning_rate'], p['covariance_floor'])
            proposal = np.clip(proposal * sigma, agent.act_min, agent.act_max)
    # Earlier cycles only adapt the proposal; output uses the final cycle alone.
    agent.exp_weights = weights
    agent.mpopi_final_actions = actions.copy()
    agent.mpopi_final_costs = costs.copy()
    agent.trajectory = np.clip(np.einsum('n,nhj->hj', weights, actions),
                               agent.act_min, agent.act_max)
    return agent.trajectory
