"""Sampling-based solvers for whole-body MPPI, one module per method.

    mode       module        method
    ---------  ------------  -----------------------------------------------------
    mppi       mppi.py       one batch with fixed Gaussian noise (RT-MPPI)
    dial-mpc   dial_mpc.py   iterative MPPI with annealed noise (default, no flag)
    cma-mppi   cma_mppi.py   learned diagonal covariance, kept across control cycles
    mpopi      mpopi.py      elite full-covariance proposal, then one MPPI batch
    mbd        mbd.py        model-based diffusion with a Monte Carlo score

Every solver module provides
    NAME                                  mode name and CLI flag (--NAME)
    HELP                                  CLI help text
    optimize(agent, obs, evaluate_cost)   plan of shape (horizon, act_dim)
and, when it needs them,
    setup(agent, params)    read and validate its YAML parameters at construction
    reset(agent)            clear its adaptation state and diagnostics
    configure(agent)        overrides applied when its mode is selected

Shared pieces: base.py (MPPISolver state and warm start), common.py (rollout
budget, knots, weights) and options.py (CLI flags).
"""
from whole_body_mppi.control.solvers import cma_mppi, dial_mpc, mbd, mpopi, mppi

SOLVERS = {module.NAME: module for module in (mppi, dial_mpc, cma_mppi, mpopi, mbd)}
DEFAULT_MODE = dial_mpc.NAME  # no flag: the YAML iterations and annealing
