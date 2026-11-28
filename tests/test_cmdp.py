"""Analytic policy and solver checks independent of the clinical dataset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse

from icu_sepsis_cmdp.env_loader import load_model
from icu_sepsis_cmdp.mdp_ops import evaluate, recover_policy
from icu_sepsis_cmdp.solvers import admm_lp, alm_npg, lp_exact, npg_pd, pd_pg


def make_model(states, actions, transitions, rewards, costs, d0, expert):
    n = len(d0)
    states = np.asarray(states)
    transition = sparse.csr_matrix(transitions, dtype=float)
    origin = sparse.csr_matrix((np.ones(len(states)), (states, np.arange(len(states)))),
                               shape=(n, len(states)))
    return SimpleNamespace(n=n, states=states, actions=np.asarray(actions),
                           P=transition, B=(origin - transition.T).tocsc(),
                           r=np.asarray(rewards), C=np.asarray(costs, dtype=float),
                           d0=np.asarray(d0), gamma=1.0, expert=np.asarray(expert))


def one_step_model():
    # Only actions 0, 3 and 15 exist in the initial state. Its two budget
    # constraints independently fix the probabilities of actions 3 and 15.
    return make_model(
        [0, 0, 0, 1, 1], [0, 3, 15, 2, 5], np.zeros((5, 2)),
        [.1, .7, .9, .2, .4], [[0, 1, 0, 0, 1], [0, 0, 1, 0, 1]],
        [1., 0.], [.4, .3, .3, .25, .75],
    )


def sequential_model():
    # The second state's visit frequency depends on the first-state policy.
    return make_model(
        [0, 0, 1, 1], [0, 3, 0, 3], [[0, .8], [0, .1], [0, .3], [0, 0]],
        [.05, .6, .3, .9], [[0, 1, 1, 0], [1, 0, 0, 1]],
        [1., 0.], [.6, .4, .3, .7],
    )


def policy_from_logits(model, logits):
    policy = np.empty_like(logits)
    for state in range(model.n):
        mask = model.states == state
        weights = np.exp(logits[mask] - logits[mask].max())
        policy[mask] = weights / weights.sum()
    return policy


class CMDPTests(unittest.TestCase):
    def test_loader_masks_forbidden_actions_and_decodes_doses(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "extras").mkdir()
            (root / "metadata.json").write_text(json.dumps({"n_states": 5, "n_actions": 25}))
            (root / "extras/admissibleActions.txt").write_text(
                "3 2 1 1 1\n0 3 15\n3 15\n0\n0\n0\n"
            )
            expert = np.zeros((5, 25))
            expert[0, [0, 3, 15, 24]] = [.005, .2, .3, .495]
            # Both admissible actions are below threshold; action 15 is retained.
            expert[1, [0, 3, 15]] = [.985, .006, .009]
            tx = np.zeros((5, 25, 5))
            tx[:2, :, 2] = 1.
            tx[:2, [3, 15], 2] = 0.
            tx[:2, [3, 15], 3] = 1.
            tx[2:, :, 4] = 1.
            for filename, data in (
                ("transitionFunction.csv", tx.reshape(-1, 5)),
                ("rewardFunction.csv", [[0, 0, 0, 1, 0]]),
                ("initialStateDistribution.csv", [[.6, .4, 0, 0, 0]]),
                ("expertPolicy.csv", expert),
                ("extras/sofaScores.csv", [[10, 9, 0, 0, 0]]),
            ):
                np.savetxt(root / filename, data, delimiter=",")
            model = load_model(root)
            assert_allclose(model.states, [0, 0, 1])
            assert_allclose(model.actions, [3, 15, 15])
            assert_allclose(model.expert, [.4, .6, 1.])
            assert_allclose(model.C, [[1, 1, 0], [1, .5, .5]])
            assert_allclose(model.r, [1, 1, 1])
            self.assertAlmostEqual(model.raw_metrics[0], .6 * .5 + .4 * .015)
            # A safe self-loop without an exit invalidates the undiscounted model.
            tx[0, 3, [0, 3]] = [1., 0.]
            np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")
            with self.assertRaisesRegex(ValueError, "nonabsorbing"):
                load_model(root)
            self.assertEqual(load_model(root, gamma=.9).gamma, .9)

    def test_exact_policy_values_and_occupancy(self):
        model = sequential_model()
        result = evaluate(model, model.expert)
        # P(visit 1 after 0) = .52, P(stay in 1) = .09.
        nu = np.array([1., .52 / .91])
        mu = nu[model.states] * model.expert
        signals = np.vstack((model.r, model.C))
        assert_allclose(result.nu, nu)
        assert_allclose(result.mu, mu)
        assert_allclose(result.J, signals @ mu)
        assert_allclose(result.V @ model.d0, result.J)
        assert_allclose(result.Q, signals + (model.P @ result.V.T).T)
        assert_allclose(model.B @ result.mu, model.d0, atol=1e-12)

    def test_basic_optimum_two_budgets_and_unreachable_fallback(self):
        model = one_step_model()
        result = lp_exact.solve(model, [.2, .3])
        self.assertEqual(result.status, "optimal")
        assert_allclose(result.mu, [.5, .2, .3, 0, 0], atol=1e-8)
        assert_allclose(result.multipliers, [.6, .8], atol=1e-8)
        assert_allclose(recover_policy(model, result.mu), [.5, .2, .3, .25, .75])
        assert_allclose(evaluate(model, result.policy).J, [.46, .2, .3])
        self.assertEqual(np.count_nonzero(result.mu > 1e-8) - 1, 2)

    def test_unconstrained_and_infeasible(self):
        model = one_step_model()
        free = lp_exact.solve(model, None)
        self.assertEqual(free.status, "optimal")
        assert_allclose(evaluate(model, free.policy).J, [.9, 0, 1])
        # Every visit to the initial state costs at least one unit.
        model.C[0] += 1.
        self.assertEqual(lp_exact.solve(model, [.9, 2.]).status, "infeasible")

    def test_vanilla_policy_step_agrees_with_finite_difference(self):
        model = sequential_model()
        logits = np.log(model.expert)
        gradient = np.empty_like(logits)
        for i in range(len(logits)):
            delta = np.zeros_like(logits)
            delta[i] = 1e-5
            plus = evaluate(model, policy_from_logits(model, logits + delta)).J[0]
            minus = evaluate(model, policy_from_logits(model, logits - delta)).J[0]
            gradient[i] = (plus - minus) / 2e-5
        result = pd_pg.solve(model, [1., 1.], eta=.7, max_iter=1)
        assert_allclose(result.policy, policy_from_logits(model, logits + .7 * gradient),
                        rtol=1e-8, atol=1e-10)

    def test_natural_policy_average_preserves_mean_cost_and_reward(self):
        model = sequential_model()
        iterates = [npg_pd.solve(model, [.3, .6], max_iter=k) for k in range(1, 5)]
        mean = np.mean([result.mu for result in iterates], axis=0)
        result = iterates[-1]
        assert_allclose(result.average_mu, mean)
        avg_eval = evaluate(model, result.average_policy)
        assert_allclose(avg_eval.mu, mean)
        assert_allclose(avg_eval.J, np.vstack((model.r, model.C)) @ mean)

    def test_augmented_effective_multipliers(self):
        model = sequential_model()
        budgets = np.array([.1, .2])
        rho, eta = .5, .3
        ev = evaluate(model, model.expert)
        effective = np.maximum(0., rho * (ev.J[1:] - budgets))
        lagrangian_q = ev.Q[0] - effective @ ev.Q[1:]
        policy = policy_from_logits(model, np.log(model.expert) + eta * lagrangian_q)
        result = alm_npg.solve(model, budgets, rho=rho, eta=eta, max_iter=1, inner_steps=1)
        assert_allclose(result.policy, policy)
        expected = np.maximum(0., rho * (evaluate(model, policy).J[1:] - budgets))
        assert_allclose(result.multipliers, expected)

    def test_admm_converges_to_analytic_optimum(self):
        model = one_step_model()
        result = admm_lp.solve(model, [.2, .3], max_iter=5000, tol=1e-9)
        self.assertEqual(result.status, "converged")
        assert_allclose(evaluate(model, result.policy).J, [.46, .2, .3], atol=1e-7)
        assert_allclose(result.multipliers, [.6, .8], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
