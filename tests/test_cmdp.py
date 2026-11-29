"""Analytic policy and solver checks independent of the clinical dataset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse

from icu_sepsis_cmdp.env_loader import Model, load_model
from icu_sepsis_cmdp.mdp_ops import evaluate, fixed_price_dual, recover_policy
from icu_sepsis_cmdp.solvers import admm_lp, alm_npg, lp_exact, npg_pd, pd_pg


def make_model(states, actions, transitions, rewards, costs, d0, expert):
    n = len(d0)
    states = np.asarray(states)
    transition = sparse.csr_matrix(transitions, dtype=float)
    origin = sparse.csr_matrix(
        (np.ones(len(states)), (states, np.arange(len(states)))), shape=(n, len(states))
    )
    return Model(
        n=n,
        states=states,
        actions=np.asarray(actions),
        edge_transition=transition,
        B=(origin - transition.T).tocsc(),
        r=np.asarray(rewards),
        C=np.asarray(costs, dtype=float),
        d0=np.asarray(d0),
        gamma=1.0,
        expert=np.asarray(expert),
    )


def one_step_model():
    # Only actions 0, 3 and 15 exist in the initial state. Its two budget
    # constraints independently fix the probabilities of actions 3 and 15.
    return make_model(
        [0, 0, 0, 1, 1],
        [0, 3, 15, 2, 5],
        np.zeros((5, 2)),
        [0.1, 0.7, 0.9, 0.2, 0.4],
        [[0, 1, 0, 0, 1], [0, 0, 1, 0, 1]],
        [1.0, 0.0],
        [0.4, 0.3, 0.3, 0.25, 0.75],
    )


def sequential_model():
    # The second state's visit frequency depends on the first-state policy.
    return make_model(
        [0, 0, 1, 1],
        [0, 3, 0, 3],
        [[0, 0.8], [0, 0.1], [0, 0.3], [0, 0]],
        [0.05, 0.6, 0.3, 0.9],
        [[0, 1, 1, 0], [1, 0, 0, 1]],
        [1.0, 0.0],
        [0.6, 0.4, 0.3, 0.7],
    )


def policy_from_logits(model, logits):
    policy = np.empty_like(logits)
    for state in range(model.n):
        mask = model.states == state
        weights = np.exp(logits[mask] - logits[mask].max())
        policy[mask] = weights / weights.sum()
    return policy


def write_loader_fixture(root, *, second_state_probabilities=(0.985, 0.006, 0.009)):
    (root / "extras").mkdir()
    (root / "metadata.json").write_text(json.dumps({"n_states": 5, "n_actions": 25}))
    (root / "extras/admissibleActions.txt").write_text(
        "3 2 1 1 1\n0 3 15\n3 15\n0\n0\n0\n"
    )
    expert = np.zeros((5, 25))
    expert[0, [0, 3, 15, 24]] = [0.005, 0.2, 0.3, 0.495]
    expert[1, [0, 3, 15]] = second_state_probabilities
    tx = np.zeros((5, 25, 5))
    tx[:2, :, 2] = 1.0
    tx[:2, [3, 15], 2] = 0.0
    tx[:2, [3, 15], 3] = 1.0
    tx[2:, :, 4] = 1.0
    for filename, data in (
        ("transitionFunction.csv", tx.reshape(-1, 5)),
        ("rewardFunction.csv", [[0, 0, 0, 1, 0]]),
        ("initialStateDistribution.csv", [[0.6, 0.4, 0, 0, 0]]),
        ("expertPolicy.csv", expert),
        ("extras/sofaScores.csv", [[10, 9, 0, 0, 0]]),
    ):
        np.savetxt(root / filename, data, delimiter=",")
    return tx


class CMDPTests(unittest.TestCase):
    def test_loader_masks_forbidden_actions_and_decodes_doses(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tx = write_loader_fixture(root)
            model = load_model(root)
            assert_allclose(model.states, [0, 0, 1])
            assert_allclose(model.actions, [3, 15, 15])
            assert_allclose(model.expert, [0.4, 0.6, 1.0])
            assert_allclose(model.C, [[1, 1, 0], [1, 0.5, 0.5]])
            assert_allclose(model.r, [1, 1, 1])
            self.assertAlmostEqual(model.raw_metrics[0], 0.6 * 0.5 + 0.4 * 0.015)
            # A safe self-loop without an exit invalidates the undiscounted model.
            tx[0, 3, [0, 3]] = [1.0, 0.0]
            np.savetxt(
                root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=","
            )
            with self.assertRaisesRegex(ValueError, "nonabsorbing"):
                load_model(root)
            self.assertEqual(load_model(root, gamma=0.9).gamma, 0.9)

    def test_loader_falls_back_when_admissible_actions_have_zero_clinician_mass(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_loader_fixture(root, second_state_probabilities=(1.0, 0.0, 0.0))
            model = load_model(root, tau_hard=0.0)

        # Both actions pass the zero threshold. Only the first admissible argmax gets mass.
        second_state = model.states == 1
        assert_allclose(model.actions[second_state], [3, 15])
        assert_allclose(model.expert[second_state], [1.0, 0.0])
        self.assertEqual(model.audit["argmax_fallback_states"], 0)
        self.assertAlmostEqual(
            model.audit["raw_clinician_unsafe_action_fraction"], 0.6 * 0.495 + 0.4
        )

    def test_exact_policy_values_and_occupancy(self):
        model = sequential_model()
        result = evaluate(model, model.expert)
        # P(visit 1 after 0) = .52, P(stay in 1) = .09.
        nu = np.array([1.0, 0.52 / 0.91])
        mu = nu[model.states] * model.expert
        signals = np.vstack((model.r, model.C))
        assert_allclose(result.state_occupancy, nu)
        assert_allclose(result.edge_occupancy, mu)
        assert_allclose(result.returns, signals @ mu)
        assert_allclose(result.reward_value @ model.d0, result.reward_return)
        assert_allclose(result.cost_values @ model.d0, result.cost_returns)
        assert_allclose(
            result.reward_q, model.r + model.edge_transition @ result.reward_value
        )
        assert_allclose(
            result.cost_q, model.C + (model.edge_transition @ result.cost_values.T).T
        )
        assert_allclose(
            result.state_occupancy, np.bincount(model.states, result.edge_occupancy)
        )
        assert_allclose(model.B @ result.edge_occupancy, model.d0, atol=1e-12)

    def test_basic_optimum_two_budgets_and_unreachable_fallback(self):
        model = one_step_model()
        result = lp_exact.solve(model, [0.2, 0.3])
        self.assertEqual(result.status, "optimal")
        assert_allclose(result.edge_occupancy, [0.5, 0.2, 0.3, 0, 0], atol=1e-8)
        assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-8)
        assert_allclose(
            recover_policy(model, result.edge_occupancy), [0.5, 0.2, 0.3, 0.25, 0.75]
        )
        assert_allclose(evaluate(model, result.policy).returns, [0.46, 0.2, 0.3])
        self.assertEqual(np.count_nonzero(result.edge_occupancy > 1e-8) - 1, 2)

    def test_unconstrained_and_infeasible(self):
        model = one_step_model()
        free = lp_exact.solve(model, None)
        self.assertEqual(free.status, "optimal")
        assert_allclose(evaluate(model, free.policy).returns, [0.9, 0, 1])
        # Every visit to the initial state costs at least one unit.
        model.C[0] += 1.0
        self.assertEqual(lp_exact.solve(model, [0.9, 2.0]).status, "infeasible")

    def test_vanilla_policy_step_agrees_with_finite_difference(self):
        model = sequential_model()
        logits = np.log(model.expert)
        gradient = np.empty_like(logits)
        for i in range(len(logits)):
            delta = np.zeros_like(logits)
            delta[i] = 1e-5
            plus = evaluate(
                model, policy_from_logits(model, logits + delta)
            ).reward_return
            minus = evaluate(
                model, policy_from_logits(model, logits - delta)
            ).reward_return
            gradient[i] = (plus - minus) / 2e-5
        result = pd_pg.solve(model, [1.0, 1.0], eta=0.7, max_iter=1)
        assert_allclose(
            result.policy,
            policy_from_logits(model, logits + 0.7 * gradient),
            rtol=1e-8,
            atol=1e-10,
        )

    def test_natural_policy_average_preserves_mean_cost_and_reward(self):
        model = sequential_model()
        iterates = [npg_pd.solve(model, [0.3, 0.6], max_iter=k) for k in range(1, 5)]
        mean = np.mean([result.edge_occupancy for result in iterates], axis=0)
        result = iterates[-1]
        assert_allclose(result.average_edge_occupancy, mean)
        avg_eval = evaluate(model, result.average_policy)
        assert_allclose(avg_eval.edge_occupancy, mean)
        assert_allclose(avg_eval.returns, np.vstack((model.r, model.C)) @ mean)

    def test_augmented_effective_multipliers(self):
        model = sequential_model()
        budgets = np.array([0.1, 0.2])
        rho, eta = 0.5, 0.3
        ev = evaluate(model, model.expert)
        effective = np.maximum(0.0, rho * (ev.cost_returns - budgets))
        lagrangian_q = ev.reward_q - effective @ ev.cost_q
        policy = policy_from_logits(model, np.log(model.expert) + eta * lagrangian_q)
        result = alm_npg.solve(
            model, budgets, rho=rho, eta=eta, max_iter=1, inner_steps=1
        )
        assert_allclose(result.policy, policy)
        expected = np.maximum(
            0.0, rho * (evaluate(model, policy).cost_returns - budgets)
        )
        assert_allclose(result.budget_multipliers, expected)

    def test_fixed_price_dual_and_signed_gap(self):
        model = one_step_model()
        d = np.array([0.2, 0.3])
        upper, edges, residual = fixed_price_dual(model, d, [0.0, 0.0])
        self.assertAlmostEqual(upper, 0.9)
        self.assertLessEqual(residual, 1e-12)
        ref = lp_exact.solve(model, d)
        upper, _, _ = fixed_price_dual(model, d, ref.budget_multipliers, edges)
        self.assertAlmostEqual(upper, ref.edge_occupancy @ model.r)
        self.assertLess(upper - 0.9, 0.0)  # The reward-only maximizer exceeds budget.
        with self.assertRaises(ValueError):
            fixed_price_dual(model, d, [-0.1, 0.0])

    def test_dual_bellman_greedy_on_multistep_model(self):
        import itertools

        model = sequential_model()
        d, prices = np.array([0.2, 0.7]), np.array([0.1, 0.3])
        rewards = []
        for a, b in itertools.product((0, 1), repeat=2):
            policy = np.array([a, 1 - a, b, 1 - b])
            reward, *costs = evaluate(model, policy).returns
            rewards.append(reward + prices @ (d - costs))
        upper, _, residual = fixed_price_dual(model, d, prices)
        self.assertAlmostEqual(upper, max(rewards))
        self.assertLessEqual(residual, 1e-12)

    def test_normalized_prices_match_explicitly_scaled_model(self):
        model = sequential_model()
        d = np.array([0.2, 0.6])
        scaled = replace(model, C=model.C / d[:, None])
        for solver in (npg_pd, alm_npg):
            raw = solver.solve(scaled, np.ones(2), max_iter=4)
            norm = solver.solve(model, d, max_iter=4, normalize=True)
            assert_allclose(norm.policy, raw.policy)
            assert_allclose(norm.budget_multipliers, raw.budget_multipliers / d)
            assert_allclose(
                [norm.trace[-1]["cost1"], norm.trace[-1]["cost2"]],
                model.C @ norm.edge_occupancy,
            )
            with self.assertRaisesRegex(ValueError, "positive budgets"):
                solver.solve(model, [0.0, 0.6], normalize=True)

    def test_initial_checkpoint_recovers_mean_and_tail_from_initial_occupancy(self):
        model = sequential_model()
        initial = evaluate(model, model.expert)
        result = npg_pd.solve(
            model, [0.3, 0.6], max_iter=4, log_every=3, checkpoints=[0]
        )
        self.assertEqual(set(result.checkpoints), {0, 4})
        self.assertEqual([row["iteration"] for row in result.trace], [0, 3, 4])
        row = result.trace[0]
        self.assertEqual((row["updates"], row["evaluations"]), (0, 1))
        for variant in ("avg", "tail"):
            policy = result.checkpoints[0][variant]
            assert_allclose(policy, model.expert)
            assert_allclose(
                evaluate(model, policy).edge_occupancy, initial.edge_occupancy
            )
            metrics = [row[f"{variant}_{key}"] for key in ("reward", "cost1", "cost2")]
            assert_allclose(metrics, initial.returns)

    def test_tail_averages_use_each_endpoints_second_half(self):
        model = sequential_model()
        d = [0.3, 0.6]
        final = npg_pd.solve(model, d, max_iter=6, checkpoints=[3, 4], log_every=6)
        mus = [npg_pd.solve(model, d, max_iter=k).edge_occupancy for k in range(1, 7)]
        for k in (3, 4, 6):
            tail = np.mean(mus[k // 2 : k], axis=0)
            ev = evaluate(model, final.checkpoints[k]["tail"])
            assert_allclose(ev.edge_occupancy, tail)
            checkpoint = next(r for r in final.trace if r["iteration"] == k)
            assert_allclose(
                [
                    checkpoint["tail_reward"],
                    checkpoint["tail_cost1"],
                    checkpoint["tail_cost2"],
                ],
                ev.returns,
            )
        assert_allclose(final.tail_edge_occupancy, np.mean(mus[3:], axis=0))

    def test_relaxed_adaptive_admm_rescales_dual(self):
        model = one_step_model()
        for adaptive in (False, True):
            result = admm_lp.solve(
                model,
                [0.2, 0.3],
                rho=0.01 if adaptive else 1.0,
                max_iter=10000,
                tol=1e-9,
                alpha=1.6,
                adaptive=adaptive,
            )
            self.assertEqual(result.status, "converged")
            assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-7)
            assert_allclose(
                evaluate(model, result.policy).returns, [0.46, 0.2, 0.3], atol=1e-7
            )
            for key in ("primal_residual", "dual_residual"):
                self.assertLessEqual(result.diagnostics[key], 1e-9)
            if adaptive:
                self.assertGreater(result.diagnostics["rho_updates"], 0)

    def test_benchmark_dual_fields_and_snapshot_timing(self):
        from experiments.benchmark_runs import run_method

        model = one_step_model()
        d = np.array([0.2, 0.3])
        ref = lp_exact.solve(model, d)
        rows, summaries, saved, times = run_method(
            model,
            d,
            ref,
            "NPG-PD",
            npg_pd,
            dict(max_iter=5, log_every=2, checkpoints=[3]),
        )
        self.assertEqual(
            {series.label for series in saved}, {"NPG-PD", "NPG-PD mean", "NPG-PD tail"}
        )
        self.assertEqual(len(summaries), 6)
        for row in rows:
            self.assertAlmostEqual(
                row["duality_gap"], row["dual_value"] - row["reward"]
            )
            self.assertGreaterEqual(row["dual_suboptimality"], -1e-12)
            self.assertEqual(
                row["feasible"], max(row["violation1"], row["violation2"]) <= 1e-8
            )
            self.assertLessEqual(row["core_s"], row["elapsed_s"])
        self.assertGreater(times["diagnostic_s"], 0.0)
        self.assertGreater(times["core_s"], 0.0)

    def test_archive_reconstructs_feasible_average_at_its_checkpoint(self):
        from experiments.benchmark_runs import PolicySeries, best_feasible_npg

        model = sequential_model()
        budgets = np.array([2.0, 2.0])
        params = dict(max_iter=5, normalize=True, checkpoints=[3], log_every=5)
        trial = npg_pd.solve(model, budgets, **params)
        method = "custom NPG label"
        for variant in ("last", "avg", "tail"):
            expected = trial.checkpoints[3][variant]
            reward, cost1, cost2 = evaluate(model, expected).returns
            row = dict(
                series=PolicySeries(method, variant),
                iteration=3,
                duality_gap=0.2,
                reward=reward,
                cost1=cost1,
                cost2=cost2,
                feasible=True,
            )
            infeasible = dict(row, reward=reward + 0.1, feasible=False)
            other_solver = dict(
                row, series=PolicySeries("NPG-PD lookalike"), reward=reward + 0.2
            )
            policy, summary = best_feasible_npg(
                model, budgets, [row, infeasible, other_solver], {method: params}
            )
            assert_allclose(policy, expected)
            self.assertEqual(summary["updates"], 3)
            self.assertEqual(summary["algorithm"], row["series"].label)
            self.assertEqual(
                best_feasible_npg(model, budgets, [infeasible], {method: params}),
                (None, None),
            )

    def test_alm_checkpoints_count_outer_iterations_and_policy_updates(self):
        model = sequential_model()
        result = alm_npg.solve(
            model, [0.3, 0.6], max_iter=3, inner_steps=4, checkpoints=[1], log_every=2
        )
        self.assertEqual(set(result.checkpoints), {1, 3})
        self.assertEqual(
            [(r["iteration"], r["updates"], r["evaluations"]) for r in result.trace],
            [(0, 0, 1), (1, 4, 5), (2, 8, 9), (3, 12, 13)],
        )
        assert_allclose(
            result.checkpoints[1]["last"],
            alm_npg.solve(model, [0.3, 0.6], max_iter=1, inner_steps=4).policy,
        )

    def test_admm_converges_to_analytic_optimum(self):
        model = one_step_model()
        result = admm_lp.solve(model, [0.2, 0.3], max_iter=5000, tol=1e-9)
        self.assertEqual(result.status, "converged")
        assert_allclose(
            evaluate(model, result.policy).returns, [0.46, 0.2, 0.3], atol=1e-7
        )
        assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
