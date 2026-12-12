"""Exact and iterative solvers for the three-budget trajectory-KL EXP CMDP."""

from .common import (
    REFERENCE_TOL,
    ConicSolution,
    ExpResult,
    policy_metrics,
    trajectory_budgets,
    within_reference_tol,
    zero_radius,
)
from .projection import project_exp_cone
from .certificates import (
    certificates_within_tolerance,
    exp_violation,
    kkt_certificate,
    refine_prices,
    verify_bellman_dual,
)
from .cone_exact import slater_witness, solve as solve_exact
from .radii import (
    CLARABEL_RADIUS_OPTIONS,
    FACE_INDICATOR_TOL,
    solve_min_kl,
    solve_saturation_kl,
)
from .dual_second_order import solve as solve_dual_second_order
from .admm import solve as solve_admm
from .npg_pd import solve as solve_npg_pd

__all__ = [
    "CLARABEL_RADIUS_OPTIONS",
    "ConicSolution",
    "ExpResult",
    "FACE_INDICATOR_TOL",
    "REFERENCE_TOL",
    "certificates_within_tolerance",
    "exp_violation",
    "kkt_certificate",
    "policy_metrics",
    "project_exp_cone",
    "refine_prices",
    "slater_witness",
    "solve_admm",
    "solve_dual_second_order",
    "solve_exact",
    "solve_min_kl",
    "solve_npg_pd",
    "solve_saturation_kl",
    "trajectory_budgets",
    "verify_bellman_dual",
    "within_reference_tol",
    "zero_radius",
]
