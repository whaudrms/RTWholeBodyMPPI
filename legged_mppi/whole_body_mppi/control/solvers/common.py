"""Building blocks shared by every solver: rollout budget, knots and weights."""
import numpy as np
from scipy.interpolate import CubicSpline


# Rollout budget ---------------------------------------------------------------

def sample_counts(total, iterations):
    """Split the per-cycle rollout budget as evenly as possible: 10/3 -> [4, 3, 3]."""
    if (not isinstance(total, (int, np.integer))
            or not isinstance(iterations, (int, np.integer))
            or iterations < 1 or total < 2 * iterations):
        raise ValueError('Require integer n_samples >= 2 * n_iterations (total rollout budget)')
    quotient, remainder = divmod(total, iterations)
    return [quotient + (index < remainder) for index in range(iterations)]


def rollout_batches(agent, obs):
    """Yield (count, initial_state) for each iteration of one control cycle.

    Expose only the active state buffer to task cost callbacks each stage.
    """
    counts = sample_counts(agent.n_samples, agent.n_iterations)
    agent.iteration_sample_counts = counts
    storage = getattr(agent, '_rollout_storage', agent.state_rollouts)
    agent._rollout_storage = storage
    for count in counts:
        agent.state_rollouts = storage[:count]
        initial_state = np.repeat(np.array([np.concatenate([[0], obs])]), count, axis=0)
        yield count, initial_state


def rollout_costs(agent, actions, initial_state, evaluate_cost):
    """Integrate the candidate plans into agent.state_rollouts and return their costs."""
    agent.rollout_func(agent.state_rollouts, actions, initial_state,
                       num_workers=agent.num_workers, nstep=agent.horizon)
    return np.asarray(evaluate_cost(actions))


# Knots ------------------------------------------------------------------------

def knot_indices(agent, label):
    """Time steps holding decision variables: spline knots (cubic) or every step (normal)."""
    if agent.sample_type == 'cubic':
        indices = np.round(np.linspace(0, agent.horizon - 1, agent.n_knots)).astype(int)
        if len(indices) < 2 or np.any(np.diff(indices) <= 0):
            raise ValueError(f'{label} cubic sampling requires distinct knots within the horizon')
        return indices
    if agent.sample_type == 'normal':
        return np.arange(agent.horizon)
    raise ValueError(f'Unsupported {label} sample type: {agent.sample_type}')


def knots_to_actions(agent, indices, knots):
    """Bounded plan(s) over the horizon from knot values of shape (..., knots, act_dim)."""
    if agent.sample_type == 'cubic':
        knots = CubicSpline(indices, knots, axis=knots.ndim - 2)(np.arange(agent.horizon))
    return np.clip(knots, agent.act_min, agent.act_max)


def positive_sigma(agent, label):
    """noise_sigma as the per-axis unit of solvers that work in normalized coordinates."""
    sigma = np.asarray(agent.noise_sigma)
    if sigma.shape != (agent.act_dim,) or not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError(f'{label} requires positive finite noise_sigma per action axis')
    return sigma


# Weights ----------------------------------------------------------------------

def solver_temperature(agent, params):
    """The solver's own `temperature` (its YAML section) or, unset, the shared lambda."""
    value = params.get('temperature')
    return agent.temperature if value is None else value


def check_temperature(params, label):
    value = params.get('temperature')
    if value is not None and not (np.isfinite(value) and value > 0):
        raise ValueError(f'{label} temperature must be positive and finite (or unset for lambda)')


def finite_costs(costs, label):
    """Mask of usable rollouts; non-finite costs get zero weight."""
    finite = np.isfinite(costs)
    if not finite.any():
        raise FloatingPointError(f'All {label} rollout costs are non-finite')
    return finite


def best_indices(costs, mask, count):
    """Indices of the `count` lowest costs within mask (stable for ties)."""
    candidates = np.flatnonzero(mask)
    return candidates[np.argsort(costs[candidates], kind='stable')[:count]]


def exp_weights(costs, temperature, mask):
    """Normalized exp(-(c - c_min) / temperature) over mask, zero elsewhere."""
    weights = np.zeros(len(costs))
    weights[mask] = np.exp(-(costs[mask] - costs[mask].min()) / temperature)
    return weights / weights.sum()
