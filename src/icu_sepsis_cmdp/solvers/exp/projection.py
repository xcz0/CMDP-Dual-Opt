"""Batched Euclidean projection in the coordinate order (x, y, z), y exp(x/y) <= z."""

import numpy as np

from ..._types import ArrayLike, FloatArray

_LOG_RATIO_CAP = 45.0
_MAX_NEWTON_ITERS = 80
_NEWTON_RTOL = 2e-14


def _ray_slope_bracket(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Bracket k = x/y so primal ray y >= 0 and normal coefficient d >= 0."""
    # The nearest ray is y*(k, 1, exp(k)). Its normal is d*(1, 1-k, -exp(-k)).
    # Beyond |k| = _LOG_RATIO_CAP the omitted normalized coordinates are below roundoff.
    cap = _LOG_RATIO_CAP
    lo = np.full_like(a, -cap)
    hi = np.full_like(a, cap)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lo = np.maximum(lo, np.where(a > 0, 1.0 - b / a, -cap))
        lo = np.maximum(lo, np.where(b < 0, a / b, -cap))
        hi = np.minimum(hi, np.where(a < 0, 1.0 - b / a, cap))
        hi = np.minimum(hi, np.where(b > 0, a / b, cap))
    return np.clip(lo, -cap, cap), np.clip(hi, -cap, cap)


def _solve_ray_slope(
    a: FloatArray, b: FloatArray, c: FloatArray, lo: FloatArray, hi: FloatArray
) -> FloatArray:
    """Solve y*exp(k) - d*exp(-k) = c via safeguarded Newton on [lo, hi]."""
    k = np.clip(np.zeros_like(a), lo, hi)
    # Leave slack beyond the largest bracket width so endpoint rounding is
    # handled by the trial comparison.
    step_limit = 4.0 * _LOG_RATIO_CAP
    for _ in range(_MAX_NEWTON_ITERS):
        denom = k * (k - 1.0) + 1.0
        y = (b + (k - 1.0) * a) / denom
        d = (a - k * b) / denom
        dy = (a - (2.0 * k - 1.0) * y) / denom
        dd = (-b - (2.0 * k - 1.0) * d) / denom

        # Scale both residual and derivative by exp(-|k|) to prevent overflow.
        pos = np.exp(np.minimum(2.0 * k, 0.0))
        neg = np.exp(np.minimum(-2.0 * k, 0.0))
        residual = pos * y - neg * d - c * np.exp(-np.abs(k))
        derivative = pos * (y + dy) + neg * (d - dd)

        lo = np.where(residual < 0, k, lo)
        hi = np.where(residual >= 0, k, hi)

        # Reject oversized steps before dividing by a potentially subnormal derivative.
        can_try_newton = (derivative > 0) & (
            np.abs(residual) <= step_limit * derivative
        )
        step = np.divide(
            residual, derivative, out=np.zeros_like(k), where=can_try_newton
        )
        trial = k - step
        use_newton = can_try_newton & (trial >= lo) & (trial <= hi)
        updated = np.where(use_newton, trial, 0.5 * (lo + hi))
        if np.all(np.abs(updated - k) <= _NEWTON_RTOL * (1.0 + np.abs(k))):
            return updated
        k = updated
    raise ArithmeticError("exponential cone projection did not converge")


def _reconstruct_surface_point(
    a: FloatArray, b: FloatArray, c: FloatArray, k: FloatArray
) -> FloatArray:
    """Recover (x, y, z) on the curved boundary using the well-conditioned sign of k."""
    denom = k * (k - 1.0) + 1.0
    d = (a - k * b) / denom
    z = np.maximum(c + d * np.exp(-k), 0.0)
    y = np.maximum((b + (k - 1.0) * a) / denom, 0.0)
    y = np.where(k >= 0, z * np.exp(-k), y)
    z = np.where(k < 0, y * np.exp(k), z)
    x = k * y

    # The ray can be steeper than the finite numerical bracket at k <= -_LOG_RATIO_CAP.
    extreme = k <= -_LOG_RATIO_CAP
    x = np.where(extreme, np.minimum(a, 0.0), x)
    y = np.where(extreme, np.maximum(b, 0.0), y)
    z = np.where(extreme, 0.0, z)
    return np.column_stack((x, y, z))


def _project_surface(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    lo, hi = _ray_slope_bracket(a, b)
    k = _solve_ray_slope(a, b, c, lo, hi)
    return _reconstruct_surface_point(a, b, c, k)


def project_exp_cone(points: ArrayLike) -> FloatArray:
    """Project triples onto the closed exponential cone, including its flat face."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("expected finite exponential-cone triples")

    scale = np.max(np.abs(pts), axis=1)
    a, b, c = (pts / np.where(scale > 0, scale, 1.0)[:, None]).T
    projected = np.zeros_like(pts)

    face = (a <= 0) & (b <= 0)
    projected[face, 0] = a[face]
    projected[face, 2] = np.maximum(c[face], 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        inside = (b > 0) & (c > 0) & (a <= b * (np.log(c) - np.log(b)))
        polar = (a > 0) & (c < 0) & (b <= a * (1.0 + np.log(-c) - np.log(a)))
    projected[inside] = np.column_stack((a[inside], b[inside], c[inside]))

    curved = ~(face | inside | polar)
    if np.any(curved):
        projected[curved] = _project_surface(a[curved], b[curved], c[curved])
    return projected * scale[:, None]
