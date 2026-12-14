"""Equilibrium linearization of the sequential policy and projected-price updates."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Any

import numpy as np
from scipy.optimize import least_squares, minimize

from .._types import BoolArray, FloatArray
from ..core import (
    Model,
    evaluate,
    finite_kl_subgraph,
    trajectory_kl,
    trajectory_kl_dual,
)
from ..solvers.base import SolverResult
from ..solvers.lp.regularized import soft_model, temperature


@dataclass(frozen=True)
class Setting:
    family: str
    sweep: str = "baseline"
    factor: float = 1.0
    eta: float = 0.5
    dual_step: float = 0.02
    kl_step: float = 0.02
    tau: float = 0.0

    @property
    def method(self) -> str:
        return f"{self.family}/{self.sweep}/{self.factor:g}"


def settings(matched_tau: float) -> list[Setting]:
    cases = []
    for family in ("lp", "entropy", "annealed", "fixed_kl", "exact_kl", "exp"):
        tau = 0.0
        if family in ("entropy", "annealed"):
            tau = 0.001
        elif family in ("fixed_kl", "exact_kl"):
            tau = matched_tau
        base = Setting(family, tau=tau)
        cases.append(base)
        keys = ["dual_step"]
        if family != "exact_kl":
            keys.append("eta")
        if family == "exp":
            keys.append("kl_step")
        if tau:
            keys.append("tau")
        for key in keys:
            for factor in (0.5, 2.0):
                cases.append(
                    replace(
                        base,
                        sweep=key,
                        factor=factor,
                        **{key: factor * getattr(base, key)},
                    )
                )
    return cases


@dataclass
class Equilibrium:
    reward: float
    prices: FloatArray
    slack: FloatArray
    gram: FloatArray
    policy_dimension: int
    stationarity_residual: float
    # LP only: advantage of actions absent from the optimal policy.
    boundary_advantages: FloatArray
    # Independent dual curvature for the fixed-temperature exact-inner control.
    fd_hessian: FloatArray | None = None


def _fixed_prices(
    model: Model, limits: FloatArray, tau: float, start: FloatArray
) -> FloatArray:
    """Fit the two-price complementarity system with a warm-started soft oracle."""
    support = finite_kl_subgraph(model)
    value = None

    def objective(prices: FloatArray) -> tuple[float, FloatArray]:
        nonlocal value
        dual = trajectory_kl_dual(
            model,
            np.r_[limits[:2], 0.0],
            np.r_[prices, tau],
            support=support,
            value=value,
        )
        value = dual.value
        return dual.objective, dual.budget_slack[:2]

    fit = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None)] * 2,
        options=dict(ftol=1e-15, gtol=1e-12),
    )
    # Polish the active coordinates only; a slack budget has exactly zero price.
    p = np.maximum(fit.x, 0.0)
    active = (p > 1e-9) | (objective(p)[1] < -1e-8)
    p[~active] = 0.0
    if active.any():

        def residual(x: FloatArray) -> FloatArray:
            trial = p.copy()
            trial[active] = x
            return objective(trial)[1][active]

        polish = least_squares(
            residual,
            p[active],
            bounds=(0.0, np.inf),
            xtol=1e-14,
            ftol=1e-14,
            gtol=1e-14,
        )
        p[active] = polish.x
    return p


def _cost_hessian(
    model: Model, limits: FloatArray, prices: FloatArray, tau: float, value: FloatArray
) -> FloatArray:
    """Independent derivatives of the exact inner solution's clinical slacks."""
    sub = finite_kl_subgraph(model)

    def slack(p: FloatArray) -> FloatArray:
        return trajectory_kl_dual(
            model, np.r_[limits[:2], 0.0], np.r_[p, tau], support=sub, value=value
        ).budget_slack[:2]

    columns = []
    for j in range(2):
        delta = np.eye(2)[j] * 1e-7
        if prices[j] >= 1e-7:
            columns.append((slack(prices + delta) - slack(prices - delta)) / 2e-7)
        else:
            columns.append(
                (
                    -3 * slack(prices)
                    + 4 * slack(prices + delta)
                    - slack(prices + 2 * delta)
                )
                / 2e-7
            )
    return np.column_stack(columns)


def equilibrium(
    model: Model,
    limits: FloatArray,
    reference: SolverResult,
    tau: float,
    *,
    entropy: bool = False,
    learned: bool = False,
) -> Equilibrium:
    """Compute policy tangent covariance and check Bellman optimality on its face."""
    if reference.budget_multipliers is None:
        raise ValueError("reference has no certified prices")
    prices = reference.budget_multipliers.copy()
    opt_model = soft_model(model, tau, entropy)
    if tau > 0 and not learned:
        prices = _fixed_prices(opt_model, limits, tau, prices[:2])
    dual = trajectory_kl_dual(opt_model, limits, np.r_[prices[:2], tau])
    hessian = None
    absent = np.empty(0)
    if tau == 0:
        # Occupancy LP fixes the visited-state mixture. Complete zero-visit states
        # with an optimal continuation so off-face advantages are well defined.
        sol = reference.last_solution
        visits = np.bincount(
            model.edge_states, sol.edge_occupancy, minlength=model.n_states
        )
        policy = np.where(visits[model.edge_states] > 0, sol.policy, dual.policy)
    else:
        policy = dual.policy
        if not learned and not entropy:
            hessian = _cost_hessian(model, limits, prices, tau, dual.value)
    ev = evaluate(model, policy, with_kl=True, with_entropy=entropy)
    budget_q = ev.cost_q.copy()
    q = ev.reward_q - prices[:2] @ ev.cost_q
    if tau > 0:
        assert ev.kl_value is not None
        future = ev.entropy_value if entropy else -ev.kl_value
        assert future is not None
        q += tau * (model.edge_transition @ future)
        # Bellman log probabilities remain finite when exp(log p) underflows.
        log_ratio = (
            opt_model.reward
            - prices[:2] @ model.costs
            + model.edge_transition @ dual.value
            - dual.value[model.edge_states]
        ) / tau
        log_penalty = (
            log_ratio + np.log(opt_model.reference_policy) if entropy else log_ratio
        )
        q -= tau * log_penalty
        if learned:
            budget_q = np.vstack(
                [budget_q, log_ratio + model.edge_transition @ ev.kl_value]
            )
        dimension = len(policy) - model.n_states
    else:
        dimension = int(np.count_nonzero(policy) - model.n_states)

    def center(row: FloatArray) -> FloatArray:
        mean = np.bincount(model.edge_states, policy * row, minlength=model.n_states)
        return row - mean[model.edge_states]

    advantage = center(q)
    residual = float(np.max(np.abs(advantage)))
    if tau == 0:
        absent = advantage[policy == 0]
        residual = max(
            float(np.max(abs(advantage[policy > 0]))), float(absent.max(initial=0.0))
        )
    centered = np.stack([center(row) for row in budget_q])
    gram = (centered * ev.edge_occupancy) @ centered.T
    slack = limits[:2] - ev.cost_returns
    if learned:
        slack = np.r_[slack, limits[2] - trajectory_kl(model, ev.edge_occupancy)]
    return Equilibrium(
        ev.reward_return, prices, slack, gram, dimension, residual, absent, hessian
    )


def _mode_radii(
    eq: Equilibrium, case: Setting, tau: float, active: BoolArray
) -> tuple[float, float]:
    steps = np.array([case.dual_step, case.dual_step, case.kl_step])[: len(active)]
    scale = np.sqrt(steps[active])
    covariance = scale[:, None] * eq.gram[np.ix_(active, active)] * scale
    modes = np.linalg.eigvalsh(covariance)
    if case.family == "exact_kl":
        return float(np.max(abs(1 - modes / tau), initial=0.0)), 0.0
    damping = 1 / (1 + case.eta * tau)
    # Nonzero singular modes couple one policy coordinate and one price.
    tol = np.finfo(float).eps * max(1, len(modes)) * modes.max(initial=0.0)
    positive = modes[modes > tol]
    radii = [0.0]
    if len(positive) < len(modes):
        radii.append(1.0)
    if len(positive) < eq.policy_dimension:
        radii.append(damping)
    for mode in positive:
        roots = np.roots([1.0, -(1 + damping - case.eta * damping * mode), damping])
        radii.append(float(np.max(abs(roots))))
    invading = np.exp(case.eta * eq.boundary_advantages).max(initial=0.0)
    radii.append(float(invading))
    return max(radii), max(damping if eq.policy_dimension else 0.0, float(invading))


def spectrum(eq: Equilibrium, case: Setting, tau: float) -> dict[str, Any]:
    complementarity = float(np.max(abs(np.minimum(eq.prices, eq.slack))))
    steps = np.array([case.dual_step, case.dual_step, case.kl_step])[: len(eq.prices)]
    price_residual = np.max(
        abs(np.maximum(0.0, eq.prices - steps * eq.slack) - eq.prices)
    )
    # Policy residual in relative logits (or advantage differences on the LP face).
    policy_residual = (
        0.0
        if case.family == "exact_kl"
        else 2 * case.eta / (1 + case.eta * tau) * eq.stationarity_residual
    )
    fixed_residual = max(float(price_residual), policy_residual)
    if max(complementarity, eq.stationarity_residual, fixed_residual) > 1e-8:
        raise ValueError(
            f"uncertified equilibrium for {case.method}: {complementarity}, {fixed_residual}"
        )
    active = eq.prices > 1e-8
    weak = ~active & (eq.slack <= 1e-8)
    radii = []
    policy_radius = 0.0
    for mask in product([False, True], repeat=int(weak.sum())):
        face = active.copy()
        face[weak] = mask
        radius, policy_radius = _mode_radii(eq, case, tau, face)
        radii.append(radius)
    radius = np.nan if weak.any() else radii[0]
    hessian = eq.gram[np.ix_(active, active)] / tau if tau > 0 else np.empty((0, 0))
    curvature = np.linalg.eigvalsh(hessian)
    fd_hessian_error = np.nan
    fd_error = np.nan
    if eq.fd_hessian is not None and case.family == "exact_kl" and not weak.any():
        fd = eq.fd_hessian[np.ix_(active, active)]
        fd_hessian_error = float(np.max(abs(fd - hessian), initial=0.0))
        fd_rho = max(
            abs(np.linalg.eigvals(np.eye(len(fd)) - case.dual_step * fd)), default=0.0
        )
        fd_error = float(abs(fd_rho - radius))
        if fd_hessian_error > 1e-6 * max(
            1.0, abs(hessian).max(initial=0.0)
        ) or fd_error > 1e-6 * max(1.0, radius):
            raise ValueError(f"exact-inner Hessian disagreement: {fd_error}")
    # Numerical classification band, not a certified enclosure of eigenvalues.
    band = max(1e-8, fd_error if np.isfinite(fd_error) else 0.0)
    stability = "directional" if weak.any() else "near_unit"
    if radius < 1 - band:
        stability = "attracting"
    elif radius > 1 + band:
        stability = "unstable"
    return dict(
        method=case.method,
        **asdict(case),
        equilibrium_tau=tau,
        equilibrium_reward=eq.reward,
        equilibrium_lambda1=eq.prices[0],
        equilibrium_lambda2=eq.prices[1],
        dual_curvature_min=curvature.min()
        if curvature.size and not weak.any()
        else np.nan,
        dual_curvature_max=curvature.max()
        if curvature.size and not weak.any()
        else np.nan,
        fd_hessian_error=fd_hessian_error,
        stability=stability,
        unit_tolerance=band,
        spectral_radius=radius,
        policy_radius=policy_radius,
        projection="directional" if weak.any() else "differentiable",
        branch_radius_min=min(radii),
        branch_radius_max=max(radii),
        fixed_point_residual_bound=fixed_residual,
        complementarity_residual=complementarity,
        fd_radius_error=fd_error,
    )


def equilibrium_spectra(
    model: Model,
    limits: FloatArray,
    clinical: SolverResult,
    exp: SolverResult,
    cases: Sequence[Setting],
    iterations: int,
) -> list[dict[str, Any]]:
    assert exp.budget_multipliers is not None
    cache: dict[tuple[float, bool, bool], Equilibrium] = {}
    rows = []
    for case in cases:
        frozen_steps = (
            sorted({0, iterations // 2, iterations - 1})
            if case.family == "annealed"
            else [0]
        )
        for k in frozen_steps:
            learned = case.family == "exp"
            entropy = case.family in ("annealed", "entropy")
            tau = (
                float(exp.budget_multipliers[2])
                if learned
                else temperature(case.tau, k, case.family == "annealed")
            )
            key = (tau, entropy, learned)
            if key not in cache:
                cache[key] = equilibrium(
                    model,
                    limits,
                    exp if learned else clinical,
                    tau,
                    entropy=entropy,
                    learned=learned,
                )
            row = spectrum(cache[key], case, tau)
            row["frozen_step"] = k if case.family == "annealed" else None
            rows.append(row)
    return rows
