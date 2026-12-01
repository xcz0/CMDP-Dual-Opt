"""Independent projection, iterate, and archive checks for the LP/EXP comparison."""

import csv
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest

from experiments.benchmark_trace import TRACE_COLUMNS
from icu_sepsis_cmdp.mdp_ops import evaluate, trajectory_kl
from icu_sepsis_cmdp.solvers import admm_exp, exp_cone_solver, npg_pd, npg_pd_exp
from icu_sepsis_cmdp.solvers.exp_projection import project_exp_cone
from test_cmdp import make_model, one_step_model, sequential_model, write_loader_fixture


def test_cone_projection_moreau():
    # Construct orthogonal primal and polar vectors independently. Their sum
    # projects onto the primal vector. Scale each pair across 24 orders of magnitude.
    rng = np.random.default_rng(17)
    k = np.r_[rng.uniform(-12, 12, 200), -80, 80]
    y = rng.uniform(0.01, 1, len(k)) * np.exp(-np.maximum(k, 0))
    d = rng.uniform(0.01, 1, len(k)) * np.exp(np.minimum(k, 0))
    primal = np.column_stack((k * y, y, y * np.exp(k)))
    polar = np.column_stack((d, (1 - k) * d, -d * np.exp(-k)))
    primal = np.vstack(
        (primal, [0, 1, 2], [-2, 0, 0], [-1, 0, 2], [0, 0, 0], [0, 0, 0])
    )
    polar = np.vstack(
        (polar, [0, 0, 0], [0, -3, -2], [0, -1, 0], [1, 0, -1], [0, 0, 0])
    )
    for scale in (1e-12, 1.0, 1e12):
        points = (primal + polar) * scale
        assert_allclose(project_exp_cone(points) / scale, primal, atol=3e-13)


def test_zero_price_matches_each_lp_mirror_step():
    model = sequential_model()
    options = dict(max_iter=8, log_every=1, checkpoints=range(9))
    lp = npg_pd.solve(model, [0.3, 0.4], **options)
    exp = npg_pd_exp.solve(model, [0.3, 0.4], kl_budget=100.0, **options)
    for k, row in enumerate(exp.trace):
        assert row["tau"] == 0
        for variant in ("last", "avg", "tail"):
            assert_allclose(
                exp.checkpoints[k][variant], lp.checkpoints[k][variant], atol=1e-14
            )
            mu = evaluate(model, exp.checkpoints[k][variant]).edge_occupancy
            prefix = "" if variant == "last" else variant + "_"
            assert_allclose(
                row[prefix + "trajectory_kl"], trajectory_kl(model, mu), atol=1e-14
            )


def test_future_kl_in_multistep_mirror_update():
    model = sequential_model()
    result = npg_pd_exp.solve(
        model,
        [3, 3],
        kl_budget=1e-4,
        max_iter=2,
        log_every=1,
        checkpoints=[1],
        eta=1.0,
        kl_step=2.0,
    )
    policy = result.checkpoints[1]["last"]
    tau = result.trace[1]["tau"]
    assert tau > 0
    local = policy * np.log(policy / model.expert)
    local_value = local[2:].sum() / (1 - 0.3 * policy[2])
    ev = evaluate(model, policy)
    future = np.array([0.8, 0.1, 0.3, 0]) * local_value
    logits = (
        np.log(policy) + tau * np.log(model.expert) + ev.reward_q - tau * future
    ) / (1 + tau)
    weights = np.exp(logits.reshape((2, 2)))
    assert_allclose(
        result.policy, (weights / weights.sum(axis=1)[:, None]).ravel(), atol=1e-14
    )


@pytest.mark.parametrize("solver", [npg_pd_exp, admm_exp])
def test_active_kl_boundary(solver):
    model = make_model(
        [0, 0], [0, 1], [[0], [0]], [0.0, 1.0], [[0, 0], [0, 0]], [1.0], [0.5, 0.5]
    )
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    ref = exp_cone_solver.solve(model, [1, 1], kl_budget=radius)
    assert ref.status == "optimal"
    options = dict(kl_step=0.2) if solver is npg_pd_exp else dict(tol=1e-11)
    run = solver.solve(
        model, [1, 1], kl_budget=radius, max_iter=1500, log_every=100, **options
    )
    assert_allclose(run.policy, ref.policy, atol=1e-7)
    assert_allclose(run.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-7)
    assert_allclose(model.B @ run.edge_occupancy, model.d0, atol=1e-10)
    assert_allclose(trajectory_kl(model, run.edge_occupancy), radius, atol=1e-8)


@pytest.mark.parametrize("solver", [npg_pd_exp, admm_exp])
def test_restricted_support_and_radius(solver):
    model = replace(one_step_model(), expert=np.array([0.6, 0.4, 0, 0.25, 0.75]))
    run = solver.solve(model, [1, 1], kl_budget=2, max_iter=500)
    assert_allclose(run.policy, [0, 1, 0, 0.25, 0.75], atol=1e-7)
    assert run.policy[2] == 0
    assert_allclose(run.edge_occupancy[3:], 0)
    for budgets, status in (([1, 1], "optimal"), ([0, 0], "infeasible")):
        result = solver.solve(model, budgets, kl_budget=0)
        assert result.status == status
        assert result.budget_multipliers is None
    with pytest.raises(ValueError, match="gamma=1"):
        solver.solve(replace(model, gamma=0.9), [1, 1], kl_budget=1)
    with pytest.raises(ValueError, match="kl_budget"):
        solver.solve(model, [1, 1], kl_budget=-1)


def test_benchmark_archives_and_replaces_runs(tmp_path):
    write_loader_fixture(tmp_path)
    out = tmp_path / "run"
    command = [
        sys.executable,
        "-m",
        "experiments.benchmark",
        "trajectory",
        "--data-dir",
        str(tmp_path),
        "--out-dir",
        str(out),
        "--iterations",
        "3",
        "--admm-iterations",
        "5",
        "--log-every",
        "2",
    ]
    for factor, radius in ((1.1, 1), (1.1, 0), (0.9, 0)):
        subprocess.run(
            [*command, "--budget-factor", str(factor), "--kl-budget", str(radius)],
            check=True,
        )
        report = json.loads((out / "benchmark.json").read_text())
        with (out / "trace.csv").open() as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames) == TRACE_COLUMNS
            rows = list(reader)
        with np.load(out / "policies.npz") as policies:
            if factor < 1:
                assert report["references"]["EXP"]["status"] == "infeasible"
                assert "EXP_ADMM_last" not in policies and not rows
            elif radius == 0:
                assert report["methods"]["EXP_ADMM"]["status"] == "optimal"
                assert_allclose(policies["EXP_ADMM_last"], policies["EXP_reference"])
                assert all(row["problem"] == "LP" for row in rows)
            else:
                assert set(report["methods"]) == {
                    "LP_ADMM",
                    "LP_NPG-PD",
                    "EXP_ADMM",
                    "EXP_NPG-PD",
                }
                assert {r["variant"] for r in rows} == {"last", "tail", "avg"}
                assert len(policies["EXP_NPG-PD_tail"]) == len(policies["states"])
        for figure in ("duality_gap.png", "budget_deviations.png", "multipliers.png"):
            assert (out / figure).read_bytes().startswith(b"\x89PNG")


def test_exp_affine_projection_matches_dense_equalities():
    """The reduced sparse solve must give the Euclidean projection in all coordinates."""
    from icu_sepsis_cmdp.mdp_ops import finite_kl_support
    from icu_sepsis_cmdp.solvers.admm_exp import _AffineProjection

    model = sequential_model()
    n, m = model.n, len(model.r)
    limits = np.array([0.6, 0.8, 0.5])
    projection = _AffineProjection(model, limits, *finite_kl_support(model))
    # Explicit A has interleaved (-t, mu, z) columns, then three budget slacks.
    A = np.zeros((n + m + 3, 3 * m + 3))
    A[:n, 1 : 3 * m : 3] = model.B.toarray()
    same_state = model.states[:, None] == model.states[None, :]
    A[n : n + m, 1 : 3 * m : 3] = -model.expert[:, None] * same_state
    A[n : n + m, 2 : 3 * m : 3] = np.eye(m)
    A[-3:-1, 1 : 3 * m : 3] = model.C
    A[-1, 0 : 3 * m : 3] = -1
    A[-3:, -3:] = np.eye(3)
    b = np.r_[model.d0, np.zeros(m), limits]
    w = np.random.default_rng(123).normal(size=3 * m + 3)
    y = np.linalg.solve(A @ A.T, A @ w - b)
    triples, slack, prices = projection.project(w[:-3].reshape(-1, 3), w[-3:])
    assert_allclose(np.r_[triples.ravel(), slack], w - A.T @ y, atol=1e-12)
    assert_allclose(prices, np.r_[y[:n], y[-3:]], atol=1e-12)
