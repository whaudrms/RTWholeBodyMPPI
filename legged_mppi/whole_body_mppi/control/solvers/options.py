"""Command-line selection of the solver: one flag per module in SOLVERS."""
from whole_body_mppi.control.solvers import SOLVERS


def add_mppi_mode_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    for name, module in SOLVERS.items():
        group.add_argument(f'--{name}', dest='mppi_mode', action='store_const',
                           const=name, help=module.HELP)


def apply_mppi_mode(agent, mode):
    """Select a solver; None keeps the YAML iterations and annealing (DIAL-MPC)."""
    if mode is not None and mode not in SOLVERS:
        raise ValueError(f'Unknown MPPI mode: {mode}')
    agent.mppi_mode = mode
    # Restore YAML settings when changing modes on an existing controller.
    params = getattr(agent, 'params', {})
    agent.n_iterations = params.get('n_iterations', agent.n_iterations)
    agent.beta_iteration = float(params.get('beta_iteration', agent.beta_iteration))
    agent.beta_horizon = float(params.get('beta_horizon', agent.beta_horizon))
    configure = getattr(SOLVERS.get(mode), 'configure', None)
    if configure is not None:
        configure(agent)
