"""Reference occupancy solver with clinical budgets and a trajectory KL bound."""

from dataclasses import dataclass, field

from clarabel.clarabel import (
    DefaultSettings,
    DefaultSolver,
    ExponentialConeT,
    NonnegativeConeT,
    ZeroConeT,
)
import numpy as np
from scipy import sparse
from scipy.special import rel_entr

from ..mdp_ops import (
    evaluate,
    finite_kl_support,
    recover_policy,
    trajectory_kl,
    trajectory_kl_dual,
)
from .common import SolverResult, budget_vector


REFERENCE_TOL = 1e-8


@dataclass
class ExpResult(SolverResult):
    certificate_arrays: dict[str, np.ndarray] = field(default_factory=dict)


def _cone_problem(model, budgets, kl_budget, reachable, edges, *, margin_scales=None):
    # Variables are (mu, t, nu) on reachable support, in per-episode units.
    n, m = np.count_nonzero(reachable), np.count_nonzero(edges)
    states = (reachable.cumsum() - 1)[model.states[edges]]
    edge_ids = np.arange(m)
    incidence = sparse.csc_matrix((np.ones(m), (states, edge_ids)), shape=(n, m))
    flow = sparse.hstack((model.B[reachable][:, edges], sparse.csc_matrix((n, m + n))))
    marginal = sparse.hstack((incidence, sparse.csc_matrix((n, m)), -sparse.eye(n)))
    clinical = sparse.hstack(
        (sparse.csc_matrix(model.C[:, edges]), sparse.csc_matrix((2, m + n)))
    )
    kl_row = sparse.hstack(
        (sparse.csc_matrix((1, m)), np.ones((1, m)), sparse.csc_matrix((1, n)))
    )
    # Clarabel uses b - A x in K. Each consecutive triple is (-t, mu, pi0 * nu).
    columns = np.column_stack((m + edge_ids, edge_ids, 2 * m + states))
    values = np.column_stack((np.ones(m), -np.ones(m), -model.expert[edges]))
    exp_rows = sparse.csc_matrix(
        (values.ravel(), (np.arange(3 * m), columns.ravel())), shape=(3 * m, 2 * m + n)
    )
    A = sparse.vstack((flow, marginal, clinical, kl_row, exp_rows), format="csc")
    b = np.r_[model.d0[reachable], np.zeros(n), budgets, kl_budget, np.zeros(3 * m)]
    q = np.r_[-model.r[edges], np.zeros(m + n)]
    if margin_scales is not None:
        # Phase I maximizes a free common margin. Equalities and cone rows stay fixed.
        margin_column = np.r_[np.zeros(2 * n), margin_scales, np.zeros(3 * m)]
        A = sparse.hstack((A, margin_column[:, None]), format="csc")
        q = np.r_[np.zeros_like(q), -1.0]
    cones = [ZeroConeT(2 * n), NonnegativeConeT(3)]
    cones.extend(ExponentialConeT() for _ in range(m))
    settings = DefaultSettings()
    settings.verbose = False
    settings.direct_solve_method = "qdldl"
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
    return DefaultSolver(sparse.csc_matrix((len(q), len(q))), q, A, b, cones, settings)


def policy_metrics(model, evaluation, budgets, kl_budget) -> dict:
    """Evaluate all three budgets in their original units for one policy."""
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = np.r_[evaluation.cost_returns - budgets, kl - kl_budget]
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(np.maximum(0, deviations).max()),
        policy_flow_residual=float(
            np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
        ),
    )


def slater_witness(model, budgets, *, kl_budget):
    """Verify strict feasibility on the reachable positive-prior face."""
    budgets = budget_vector(budgets)
    if model.gamma != 1 or not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError(
            "Slater verification requires gamma=1 and a finite nonnegative KL budget"
        )
    if kl_budget == 0:
        return {"status": "no_strict_witness", "reason": "zero_kl_radius"}, {}
    reachable, edges = finite_kl_support(model)
    limits = np.r_[budgets, kl_budget]
    scales = np.maximum(1.0, abs(limits))
    phase = _cone_problem(
        model, budgets, kl_budget, reachable, edges, margin_scales=scales
    ).solve()
    report: dict = {"status": "unverified", "solver_status": str(phase.status)}
    if str(phase.status) not in ("Solved", "AlmostSolved"):
        return report, {}
    margin = float(phase.x[-1])
    report["phase_margin"] = margin
    if margin <= REFERENCE_TOL:
        return report, {}

    mu = np.zeros(len(edges))
    mu[edges] = np.maximum(phase.x[: edges.sum()], 0)
    candidate = evaluate(model, recover_policy(model, mu))
    clinician = evaluate(model, model.expert)
    slack = budgets - candidate.cost_returns
    if np.min(slack / scales[:2]) <= REFERENCE_TOL:
        return report, {}
    # Preserve at least half of each clinical slack when mixing occupancies.
    increase = clinician.cost_returns - candidate.cost_returns
    alpha = 0.5 / max(1.0, float(np.max(increase / slack)))
    mixed = (1 - alpha) * candidate.edge_occupancy + alpha * clinician.edge_occupancy
    witness = evaluate(model, recover_policy(model, mixed))
    metrics = policy_metrics(model, witness, budgets, kl_budget)
    slack = -metrics["budget_deviations"]
    mass = witness.edge_occupancy[edges]
    reference = witness.state_occupancy[model.states[edges]] * model.expert[edges]
    entropy = rel_entr(mass, reference)
    t = entropy + slack[2] / (2 * len(mass))
    report.update(
        budget_slack=slack,
        clinician_fraction=alpha,
        flow_residual=metrics["policy_flow_residual"],
        min_edge_mass=float(mass.min()),
        min_epigraph_slack=float(np.min(t - entropy)),
        epigraph_budget_slack=float(kl_budget - t.sum()),
    )
    if (
        np.min(slack / scales) > REFERENCE_TOL
        and report["flow_residual"] <= REFERENCE_TOL
        and mass.min() > 0
        and report["min_epigraph_slack"] > 0
        and report["epigraph_budget_slack"] > 0
    ):
        report["status"] = "verified"
        return report, {
            "slater_occupancy": witness.edge_occupancy,
            "slater_t": t,
            "support_edges": np.flatnonzero(edges),
        }
    return report, {}


def _exp_violation(x, y, z):
    """Coordinate violations of the closed exponential cone, avoiding exp overflow."""
    violation = np.maximum.reduce((np.zeros_like(x), -y, -z))
    # For x <= 0 the exponential is bounded; y = 0 uses the closure x <= 0.
    mask = (y > 0) & (x <= 0)
    with np.errstate(over="ignore", under="ignore"):
        violation[mask] = np.maximum(
            violation[mask], y[mask] * np.exp(x[mask] / y[mask]) - z[mask]
        )
    mask = (y > 0) & (x > 0)
    # A positive x requires z >= y and x <= y log(z/y).
    violation[mask] = np.maximum.reduce(
        (
            violation[mask],
            y[mask] - z[mask],
            x[mask] + rel_entr(y[mask], np.maximum(y[mask], z[mask])),
        )
    )
    return float(np.maximum(violation, np.where(y <= 0, x, 0)).max())


def _kkt_certificate(
    model, limits, reachable, edges, solution, evaluation, policy_slack
) -> tuple[dict, dict[str, np.ndarray]]:
    n, m = int(reachable.sum()), int(edges.sum())
    mu, t, nu = np.split(np.asarray(solution.x), [m, 2 * m])
    flow_dual, marginal_dual, prices, cone = np.split(
        np.asarray(solution.z), [n, 2 * n, 2 * n + 3]
    )
    u, v, w = cone.reshape(m, 3).T
    states = (reachable.cumsum() - 1)[model.states[edges]]
    prior = model.expert[edges]
    flow = model.B[reachable][:, edges]
    clinical = model.C[:, edges]
    reference = nu[states] * prior
    cone_slack = limits - np.r_[clinical @ mu, t.sum()]
    stationarity = np.r_[
        flow.T @ flow_dual
        + marginal_dual[states]
        + clinical.T @ prices[:2]
        - model.r[edges]
        - v,
        prices[2] + u,
        -marginal_dual - np.bincount(states, prior * w),
    ]
    objective = float(model.d0[reachable] @ flow_dual + limits @ prices)
    report = dict(
        flow_residual=float(np.max(abs(flow @ mu - model.d0[reachable]))),
        marginal_residual=float(np.max(abs(np.bincount(states, mu) - nu))),
        cone_budget_slack=cone_slack,
        cone_budget_complementarity=prices * cone_slack,
        primal_cone_violation=_exp_violation(-t, mu, reference),
        price_violation=float(max(0, -prices.min())),
        dual_cone_violation=_exp_violation(-v, -u, np.e * w),
        stationarity_residual=float(np.max(abs(stationarity))),
        max_edge_complementarity=float(np.max(abs(-t * u + mu * v + reference * w))),
        policy_budget_slack=policy_slack,
        policy_budget_complementarity=prices * policy_slack,
        dual_objective=objective,
        duality_gap=objective - evaluation.reward_return,
    )
    arrays = dict(
        reachable_states=np.flatnonzero(reachable),
        support_edges=np.flatnonzero(edges),
        cone_mu=mu,
        cone_t=t,
        cone_nu=nu,
        cone_dual=cone.reshape(m, 3),
        cone_flow_dual=flow_dual,
        cone_marginal_dual=marginal_dual,
        budget_multipliers=prices,
    )
    return report, arrays


def solve(model, budgets, *, kl_budget):
    """Maximize survival under SOFA, dose and path KL budgets (in this order)."""
    budgets = budget_vector(budgets)
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    diagnostics: dict
    if kl_budget == 0:
        evaluation = evaluate(model, model.expert)
        diagnostics = dict(
            method="zero_kl",
            kkt=None,
            bellman=None,
            **policy_metrics(model, evaluation, budgets, kl_budget),
        )
        if diagnostics["budget_violation"] > REFERENCE_TOL:
            return ExpResult(None, None, None, [], "infeasible", diagnostics)
        return ExpResult(
            model.expert.copy(),
            evaluation.edge_occupancy,
            None,
            [],
            "optimal",
            diagnostics,
        )

    reachable, edges = finite_kl_support(model)
    n = int(reachable.sum())
    solution = _cone_problem(model, budgets, kl_budget, reachable, edges).solve()
    raw_status = str(solution.status)
    diagnostics = dict(
        solver_status=raw_status,
        iterations=solution.iterations,
        solve_time_s=solution.solve_time,
    )
    if np.isfinite([solution.r_prim, solution.r_dual]).all():
        diagnostics.update(
            solver_primal_residual=solution.r_prim,
            solver_dual_residual=solution.r_dual,
        )
    if raw_status in ("Solved", "AlmostSolved"):
        diagnostics.update(
            primal_objective=-solution.obj_val,
            dual_objective=-solution.obj_val_dual,
            solver_gap=abs(solution.obj_val - solution.obj_val_dual),
        )
    if raw_status != "Solved":
        status = {
            "PrimalInfeasible": "infeasible",
            "DualInfeasible": "unbounded",
            "AlmostSolved": "inaccurate",
            "AlmostPrimalInfeasible": "inaccurate",
            "AlmostDualInfeasible": "inaccurate",
            "InsufficientProgress": "inaccurate",
            "MaxIterations": "iteration_limit",
            "MaxTime": "time_limit",
        }.get(raw_status, "failed")
        return ExpResult(None, None, None, [], status, diagnostics)

    mu = np.zeros(len(edges))
    mu[edges] = np.asarray(solution.x[: np.count_nonzero(edges)])
    negative_mass = max(0.0, -float(mu.min()))
    flow_residual = float(np.max(np.abs(model.B @ mu - model.d0)))
    policy = recover_policy(model, np.maximum(mu, 0))
    evaluation = evaluate(model, policy)
    diagnostics.update(policy_metrics(model, evaluation, budgets, kl_budget))
    diagnostics.update(
        flow_residual=flow_residual,
        negative_mass=negative_mass,
        duality_gap=diagnostics["dual_objective"] - evaluation.reward_return,
    )
    errors = [
        negative_mass,
        flow_residual,
        diagnostics["policy_flow_residual"],
        diagnostics["budget_violation"],
        diagnostics["solver_gap"],
        abs(diagnostics["duality_gap"]),
    ]
    if not np.isfinite(errors).all() or max(errors) > REFERENCE_TOL:
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)
    prices = np.asarray(solution.z[2 * n : 2 * n + 3])
    limits = np.r_[budgets, kl_budget]
    kkt, arrays = _kkt_certificate(
        model,
        limits,
        reachable,
        edges,
        solution,
        evaluation,
        -diagnostics["budget_deviations"],
    )
    # Keep the raw prices in the cone certificate. Bellman requires nonnegative prices.
    bellman_prices = np.maximum(prices, 0)
    try:
        dual = trajectory_kl_dual(model, limits, bellman_prices)
    except RuntimeError as error:
        diagnostics.update(kkt=kkt, bellman={"error": str(error)})
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)
    visits = evaluation.state_occupancy
    tv = 0.5 * (visits[model.states] @ abs(policy - dual.policy)) / visits.sum()
    diagnostics.update(
        kkt=kkt,
        bellman=dict(
            objective=dual.objective,
            duality_gap=dual.objective - evaluation.reward_return,
            residual=dual.bellman_residual,
            prices=bellman_prices,
            kl_price_above_tolerance=bool(prices[2] > REFERENCE_TOL),
            budget_slack=dual.budget_slack,
            visit_weighted_policy_tv=float(tv),
        ),
    )
    errors = [
        kkt["flow_residual"],
        kkt["marginal_residual"],
        max(0, -kkt["cone_budget_slack"].min()),
        kkt["primal_cone_violation"],
        kkt["price_violation"],
        kkt["dual_cone_violation"],
        kkt["stationarity_residual"],
        kkt["max_edge_complementarity"],
        np.max(abs(kkt["cone_budget_complementarity"])),
        np.max(abs(kkt["policy_budget_complementarity"])),
        abs(kkt["duality_gap"]),
        abs(diagnostics["bellman"]["duality_gap"]),
    ]
    if not np.isfinite(errors).all() or max(errors) > REFERENCE_TOL:
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)
    arrays.update(bellman_value=dual.value, bellman_policy=dual.policy)
    return ExpResult(
        policy,
        evaluation.edge_occupancy,
        prices,
        [],
        "optimal",
        diagnostics,
        certificate_arrays=arrays,
    )
