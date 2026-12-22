"""DIAL-MPC: iterative MPPI whose noise is annealed over iterations and the horizon.

Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing
https://arxiv.org/pdf/2409.15610

Sampling : warm start + N(0, (noise_sigma * scale)^2); scale shrinks with each iteration
           and towards the start of the horizon (beta_iteration, beta_horizon)
Weights  : as MPPI, per iteration
Update   : weighted mean; the next iteration samples around it
Keeps    : the warm-start plan only
Budget   : n_samples split over n_iterations
"""
import numpy as np
from whole_body_mppi.control.solvers.mppi import iterate

NAME = 'dial-mpc'
HELP = 'Use configured iterations and covariance annealing.'


def setup(agent, params):
    """Annealing rates from the YAML; inf switches the corresponding term off."""
    agent.beta_iteration = float(params.get('beta_iteration', np.inf))
    agent.beta_horizon = float(params.get('beta_horizon', np.inf))
    if not agent.beta_iteration > 0 or not agent.beta_horizon > 0:
        raise ValueError('Invalid MPPI iteration or annealing parameters')


def annealed_noise(agent, size, iteration):
    """Gaussian knot/step noise scaled per iteration and per knot/step."""
    # Apply the square root of covariance annealing to standard deviation.
    # Scale knots before cubic interpolation.
    points = size[1]
    scale = np.exp(-0.5 * (
        iteration / (agent.beta_iteration * agent.n_iterations)
        + (points - np.arange(points)) / (agent.beta_horizon * points)))
    return (agent.random_generator.normal(size=size) * agent.noise_sigma
            * scale[None, :, None])


def optimize(agent, obs, evaluate_cost):
    return iterate(agent, obs, evaluate_cost, annealed_noise, 'DIAL-MPC')
