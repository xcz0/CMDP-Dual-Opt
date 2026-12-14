"""Three-price L-BFGS-B and projected, Armijo-damped Newton for trajectory KL."""

from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import kl_div

from ..._types import ArrayLike, FloatArray
from ...core import (
    Model,
    TrajectoryDual,
    evaluate,
    finite_kl_subgraph,
    trajectory_kl,
    trajectory_kl_dual,
)
from ..base import (
    Checkpoint,
    PolicySolution,
    RunTimer,
    SolverResult,
    iterate_metrics,
    validate_positive_int,
)
from ..lp.exact import solve as solve_lp
from .common import REFERENCE_TOL, policy_metrics, trajectory_budgets, zero_radius
from .radii import solve_saturation_kl

# Keep the smooth search off the hard-Bellman kink. Check the actual zero-price
# face separately when the optimizer reaches the numerical temperature floor.
_MIN_TAU = 1e-10


def _accurate(dual: TrajectoryDual) -> bool:
    return bool(
        -dual.budget_slack.min() <= REFERENCE_TOL
        and abs(dual.objective - dual.evaluation.reward_return) <= REFERENCE_TOL
    )


def _hessian(model: Model, x: FloatArray, dual: TrajectoryDual) -> FloatArray:
    """Occupancy-weighted covariance of clinical and KL action advantages."""
    ev = dual.evaluation
    clinical = ev.cost_q - ev.cost_values[:, model.edge_states]
    reward = ev.reward_q - ev.reward_value[model.edge_states]
    # At the soft optimum the regularized advantage is zero on visited edges.
    kl = (reward - x[:2] @ clinical) / x[2]
    advantages = np.vstack((clinical, kl))
    return (advantages * ev.edge_occupancy) @ advantages.T / x[2]


class _DualRun:
    """Warm-start Bellman queries and record accepted outer iterations."""

    def __init__(self, model: Model, limits: FloatArray) -> None:
        self.timer = RunTimer()
        self.model, self.limits = model, limits
        self.support = finite_kl_subgraph(model)
        self.prices = np.empty(0)
        self.dual: TrajectoryDual | None = None
        self.calls = 0
        self.bellman_steps = 0
        self.trace: list[Checkpoint] = []
        self.timer.finish_init()

    def query(self, prices: FloatArray) -> TrajectoryDual:
        if self.dual is not None and np.array_equal(prices, self.prices):
            return self.dual
        dual = trajectory_kl_dual(
            self.model,
            self.limits,
            prices,
            support=self.support,
            value=None if self.dual is None else self.dual.value,
        )
        self.prices, self.dual = prices.copy(), dual
        self.calls += 1
        self.bellman_steps += dual.policy_evaluations
        return self.dual

    def record(self, prices: FloatArray, dual: TrajectoryDual) -> None:
        tick, core = self.timer.begin_diagnostic()
        path_kl = float(self.limits[2] - dual.budget_slack[2])
        iteration = len(self.trace)
        self.trace.append(
            Checkpoint(
                iteration=iteration,
                updates=iteration,
                evaluations=self.calls,
                prices=prices.copy(),
                variants={"last": iterate_metrics(dual.evaluation.returns, path_kl)},
                timing=self.timer.end_diagnostic(tick, core),
            )
        )


def _armijo(
    run: _DualRun,
    x: FloatArray,
    dual: TrajectoryDual,
    direction: FloatArray,
    lower: FloatArray,
) -> tuple[FloatArray, TrajectoryDual] | None:
    step = min(1.0, (1.0 + np.max(x)) / max(1.0, np.max(np.abs(direction))))
    rounding = 4 * np.spacing(max(1.0, abs(dual.objective)))
    for _ in range(50):
        trial = np.maximum(lower, x + step * direction)
        trial[2] = max(trial[2], 0.1 * x[2])
        slope = float(dual.budget_slack @ (trial - x))
        if slope < 0:
            candidate = run.query(trial)
            # Allow the final full Newton step when the decrease is a few ulps.
            if candidate.objective <= dual.objective + 1e-4 * slope + rounding:
                return trial, candidate
        step *= 0.5
    return None


def _newton(
    run: _DualRun,
    x: FloatArray,
    max_iter: int,
) -> tuple[FloatArray, str]:
    lower = np.array([0.0, 0.0, _MIN_TAU])
    dual = run.query(x)
    for _ in range(max_iter):
        if _accurate(dual) or x[2] <= _MIN_TAU:
            return x, "stopped"
        grad = dual.budget_slack
        hess = _hessian(run.model, x, dual)
        free = (x > lower) | (grad < 0)
        direction = np.zeros(3)
        block = hess[np.ix_(free, free)]
        ridge = 1e-10 * max(1.0, float(np.linalg.norm(block, ord=np.inf)))
        direction[free] = np.linalg.solve(
            block + ridge * np.eye(sum(free)), -grad[free]
        )
        accepted = _armijo(run, x, dual, direction, lower)
        if accepted is None:
            accepted = _armijo(run, x, dual, -grad, lower)
        if accepted is None:
            return x, "line_search_failed"
        x, dual = accepted
        run.record(x, dual)
    return x, "iteration_limit"


def _lbfgsb(run: _DualRun, x: FloatArray, max_iter: int) -> tuple[FloatArray, str]:
    reason = "iteration_limit"
    anchor: TrajectoryDual | None = None
    anchor_x = x.copy()

    def objective(prices: FloatArray) -> tuple[float, FloatArray]:
        dual = run.query(prices)
        value = dual.objective
        if anchor is not None:
            # Express g(x)-g(a) without subtracting two nearly equal objectives.
            # The performance difference is priced slack plus a path divergence.
            visits = anchor.evaluation.state_occupancy[run.model.edge_states]
            ids = visits > 0
            divergence = visits[ids] @ kl_div(anchor.policy[ids], dual.policy[ids])
            if np.isfinite(divergence):
                linear = (prices - anchor_x) @ anchor.budget_slack
                value = linear + prices[2] * divergence
            else:
                value -= anchor.objective
        return float(value), dual.budget_slack

    def checkpoint(prices: FloatArray) -> None:
        dual = run.query(prices)
        run.record(prices, dual)
        if _accurate(dual):
            raise StopIteration

    for _ in range(2):
        remaining = max_iter - (len(run.trace) - 1)
        if remaining <= 0:
            break
        fit = minimize(
            objective,
            x,
            method="L-BFGS-B",
            jac=True,
            callback=checkpoint,
            bounds=[(0.0, None), (0.0, None), (_MIN_TAU, None)],
            options=dict(maxiter=remaining, ftol=0.0, gtol=1e-11, maxls=50),
        )
        x, reason = fit.x, str(fit.message)
        if _accurate(run.query(x)) or x[2] <= _MIN_TAU:
            break
        anchor_x, anchor = x.copy(), run.query(x)

    return x, reason


def _boundary_policy(
    run: _DualRun,
    x: FloatArray,
    dual: TrajectoryDual,
) -> tuple[FloatArray, FloatArray, str]:
    """Certify a hard-limit policy, allowing mixtures across a tied optimal face."""
    if _accurate(dual):
        hard = np.r_[x[:2], 0.0]
        gap = run.query(hard).objective - dual.evaluation.reward_return
        if abs(gap) <= REFERENCE_TOL:
            return hard, dual.policy, "zero_temperature_soft_mixture"

    compact = run.support.restrict_model(run.model)
    budgets, radius = run.limits[:2], run.limits[2]
    lp = solve_lp(compact, budgets, verify_dual=False)
    if lp.budget_multipliers is None or "last" not in lp.solutions:
        return x, dual.policy, "zero_temperature_lp_unverified"
    candidate = lp.last_solution
    reason = "zero_temperature_lp_face"
    if trajectory_kl(compact, candidate.edge_occupancy) > radius + REFERENCE_TOL:
        # The simplex vertex need not minimize KL among reward-optimal mixtures.
        face = solve_saturation_kl(compact, budgets)
        if (
            face.status != "optimal"
            or face.diagnostics["saturation_kl"] > radius + REFERENCE_TOL
        ):
            return x, dual.policy, "zero_temperature_face_has_no_verified_mixture"
        candidate = face.last_solution
        reason = "zero_temperature_minimum_kl_mixture"
    policy = run.support.expand_policy(run.model, candidate.policy)
    return np.r_[lp.budget_multipliers, 0.0], policy, reason


def _finalize(
    run: _DualRun,
    x: FloatArray,
    policy: FloatArray,
    reason: str,
    max_iter: int,
) -> SolverResult:
    """Independently re-evaluate the terminal pair, including hard-limit mixtures."""
    model, limits = run.model, run.limits
    tick, core = run.timer.begin_diagnostic()
    ev = evaluate(model, policy)
    metrics = policy_metrics(model, ev, limits[:2], float(limits[2]))
    verified = trajectory_kl_dual(model, limits, x, support=run.support)
    gap = verified.objective - ev.reward_return
    passed = metrics["budget_violation"] <= REFERENCE_TOL and abs(gap) <= REFERENCE_TOL
    last = run.trace[-1]
    last.prices = x.copy()
    last.evaluations = run.calls
    last.variants = {"last": iterate_metrics(ev.returns, metrics["trajectory_kl"])}
    last.solutions = {"last": PolicySolution(policy, ev.edge_occupancy)}
    last.timing = run.timer.end_diagnostic(tick, core)
    status = "optimal"
    if not passed:
        status = "iteration_limit" if last.updates >= max_iter else "inaccurate"
    return SolverResult.from_trace(
        status,
        run.trace,
        dict(
            metrics,
            duality_gap=gap,
            dual_objective=verified.objective,
            bellman_residual=verified.bellman_residual,
            stop_reason=reason,
            dual_evaluations=run.calls,
            bellman_iterations=run.bellman_steps,
        ),
    )


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    kl_budget: float,
    method: Literal["lbfgsb", "newton"] = "newton",
    max_iter: int = 200,
) -> SolverResult:
    """Minimize the finite-support EXP dual from common, cone-independent prices."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    validate_positive_int("max_iter", max_iter)
    if method not in ("lbfgsb", "newton"):
        raise ValueError("method must be lbfgsb or newton")
    if kl_budget == 0:
        return zero_radius(model, limits)

    run = _DualRun(model, limits)
    x = np.array([0.0, 0.0, 0.1])
    run.record(x, run.query(x))
    optimize = _newton if method == "newton" else _lbfgsb
    try:
        x, reason = optimize(run, x, max_iter)
    except RuntimeError as error:
        # A trial on an unbounded dual can exceed the precision of the inner
        # Bellman solve. Keep the last completed iterate for diagnostics.
        x, reason = run.trace[-1].prices.copy(), str(error)

    dual = run.query(x)
    policy = dual.policy
    # A nonsmooth optimum can stall the outer method just above the floor.
    if x[2] <= 1.01 * _MIN_TAU or (
        x[2] <= np.sqrt(REFERENCE_TOL) and not _accurate(dual)
    ):
        x, policy, reason = _boundary_policy(run, x, dual)

    return _finalize(run, x, policy, reason, max_iter)
