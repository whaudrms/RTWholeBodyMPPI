"""Exercise task-independent solver use and the task controller integration."""
import unittest

import mujoco
import numpy as np

import argparse

from whole_body_mppi.control.solvers import DEFAULT_MODE, SOLVERS
from whole_body_mppi.control.solvers.base import MPPISolver
from whole_body_mppi.control.solvers.common import solver_lambda
from whole_body_mppi.control.solvers.options import add_mppi_mode_arguments, apply_mppi_mode
from whole_body_mppi.control.controllers.base_controller import BASE_DIR, PACKAGE_ROOT
from whole_body_mppi.control.controllers.mppi_locomotion import MPPI
from whole_body_mppi.control.controllers.mppi_locomanipulation import MPPI_box_push
from whole_body_mppi.utils.tasks import TASKS


class ControlStructureTests(unittest.TestCase):
    def test_solver_without_go1_task_or_cost(self):
        model = mujoco.MjModel.from_xml_string('''
            <mujoco><worldbody><body><joint name="slide" type="slide"/>
            <geom type="sphere" size="0.1" mass="1"/></body></worldbody>
            <actuator><motor joint="slide"/></actuator></mujoco>''')
        params = dict(dt=0.01, horizon=5, n_samples=6, n_iterations=2,
                      noise_sigma=[0.1], n_workers=2, sample_type='normal',
                      n_knots=3, seed=42, **{'lambda': 0.1})
        for mode in ('mppi', 'dial-mpc', 'cma-mppi', 'mpopi', 'mbd'):
            with self.subTest(mode=mode):
                solver = MPPISolver(model, params, initial_action=[0.],
                                    action_min=[-1.], action_max=[1.])
                try:
                    apply_mppi_mode(solver, mode)
                    obs = np.zeros(model.nq + model.nv)
                    def cost(actions):
                        self.assertTrue(np.isfinite(solver.state_rollouts).all())
                        return np.sum((actions - 0.2)**2, axis=(1, 2))
                    plan = solver.optimize_actions(obs, cost)
                    self.assertEqual(plan.shape, (5, 1))
                    self.assertTrue(np.isfinite(plan).all())
                    action = solver.commit_plan(plan)
                    np.testing.assert_array_equal(action, plan[0])
                    solver.set_params(6, 0.2, 8)
                    self.assertEqual(solver.state_rollouts.shape[:2], (8, 6))
                    self.assertIsNone(solver.cma_covariance)
                    self.assertIsNone(solver.mbd_forward_trace)
                finally:
                    solver.shutdown()

    def test_solver_registry(self):
        self.assertEqual(list(SOLVERS), ['mppi', 'dial-mpc', 'cma-mppi', 'mpopi', 'mbd'])
        self.assertEqual(DEFAULT_MODE, 'dial-mpc')
        parser = argparse.ArgumentParser()
        add_mppi_mode_arguments(parser)
        for name, module in SOLVERS.items():
            with self.subTest(solver=name):
                self.assertEqual(module.NAME, name)
                self.assertTrue(module.HELP)
                self.assertTrue(callable(module.optimize))
                self.assertEqual(parser.parse_args([f'--{name}']).mppi_mode, name)
        self.assertIsNone(parser.parse_args([]).mppi_mode)
        with self.assertRaises(ValueError):
            apply_mppi_mode(MPPISolver.__new__(MPPISolver), 'unknown')

    def test_solver_lambda(self):
        model = mujoco.MjModel.from_xml_string('''
            <mujoco><worldbody><body><joint name="slide" type="slide"/>
            <geom type="sphere" size="0.1" mass="1"/></body></worldbody>
            <actuator><motor joint="slide"/></actuator></mujoco>''')
        base = dict(dt=0.01, horizon=5, n_samples=6, n_iterations=2, noise_sigma=[0.1],
                    n_workers=1, sample_type='normal', n_knots=3, seed=42, **{'lambda': 0.1})
        sections = {'cma-mppi': ('cma_mppi', 'cma_params'), 'mpopi': ('mpopi', 'mpopi_params'),
                    'mbd': ('mbd', 'mbd_params')}
        for mode, (section, attr) in sections.items():
            with self.subTest(solver=mode):
                for value in (-1.0, 0.0, np.inf, np.nan):
                    with self.assertRaises(ValueError):
                        MPPISolver(model, {**base, section: {'lambda': value}},
                                   initial_action=[0.], action_min=[-1.], action_max=[1.])
                # Unset falls back to lambda; set replaces it in that solver only.
                for section_lambda, expected in ((None, 0.1), (25.0, 25.0)):
                    params = dict(base) if section_lambda is None else {**base, section: {'lambda': section_lambda}}
                    solver = MPPISolver(model, params, initial_action=[0.],
                                        action_min=[-1.], action_max=[1.])
                    try:
                        apply_mppi_mode(solver, mode)
                        self.assertEqual(solver_lambda(solver, getattr(solver, attr)), expected)
                        self.assertEqual(solver.temperature, 0.1)
                        plan = solver.optimize_actions(np.zeros(2), lambda a: np.sum(a**2, axis=(1, 2)))
                        self.assertTrue(np.isfinite(plan).all())
                    finally:
                        solver.shutdown()

    def test_solver_sections(self):
        model = mujoco.MjModel.from_xml_string('''
            <mujoco><worldbody><body><joint name="slide" type="slide"/>
            <geom type="sphere" size="0.1" mass="1"/></body></worldbody>
            <actuator><motor joint="slide"/></actuator></mujoco>''')
        base = dict(dt=0.01, horizon=5, n_samples=6, n_iterations=2, noise_sigma=[0.1],
                    n_workers=1, sample_type='normal', n_knots=3, seed=42, **{'lambda': 0.1})
        make = lambda params: MPPISolver(model, params, initial_action=[0.],
                                         action_min=[-1.], action_max=[1.])
        # DIAL annealing lives in dial_mpc:; a missing key means no annealing (inf).
        solver = make({**base, 'dial_mpc': {'beta_iteration': 0.4}, 'mbd': None})
        try:
            self.assertEqual((solver.beta_iteration, solver.beta_horizon), (0.4, np.inf))
            apply_mppi_mode(solver, 'mppi')
            self.assertEqual(solver.beta_iteration, np.inf)
            apply_mppi_mode(solver, 'dial-mpc')
            self.assertEqual((solver.n_iterations, solver.beta_iteration), (2, 0.4))
        finally:
            solver.shutdown()
        for params in ({**base, 'beta_iteration': 0.5},           # old top-level layout
                       {**base, 'dial_mpc': {'beta_horizon': 0.}}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                make(params)

    def test_registry_resources_resolve(self):
        for task, params in TASKS.items():
            with self.subTest(task=task):
                self.assertTrue((BASE_DIR / params['config_path']).is_file())
                self.assertTrue((PACKAGE_ROOT / params['model_path']).is_file())
                self.assertTrue((PACKAGE_ROOT / params['sim_path']).is_file())

    def test_selected_plan_cost_for_both_state_layouts(self):
        for cls, task in ((MPPI, 'stand'), (MPPI_box_push, 'push_box')):
            with self.subTest(task=task):
                agent = cls(task)
                try:
                    self.assertIsNone(agent.eval_best_trajectory())
                    data = mujoco.MjData(agent.model)
                    mujoco.mj_resetDataKeyframe(agent.model, data, 1)
                    agent.update(np.r_[data.qpos, data.qvel])
                    self.assertTrue(np.isfinite(agent.eval_best_trajectory()))
                finally:
                    agent.shutdown()


if __name__ == '__main__':
    unittest.main()
