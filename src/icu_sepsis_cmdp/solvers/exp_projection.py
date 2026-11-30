"""Batched Euclidean projection in the coordinate order (x, y, z), y exp(x/y) <= z."""

import numpy as np


def project_exp_cone(points):
    """Project triples onto the closed exponential cone, including its flat face."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("expected finite exponential-cone triples")
    scale = np.max(np.abs(points), axis=1)
    a, b, c = (points / np.where(scale > 0, scale, 1)[:, None]).T
    projected = np.zeros_like(points)
    face = (a <= 0) & (b <= 0)
    projected[face, 0] = a[face]
    projected[face, 2] = np.maximum(c[face], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = (b > 0) & (c > 0) & (a <= b * (np.log(c) - np.log(b)))
        polar = (a > 0) & (c < 0) & (b <= a * (1 + np.log(-c) - np.log(a)))
    projected[inside] = np.column_stack((a[inside], b[inside], c[inside]))
    curved = ~(face | inside | polar)
    if np.any(curved):
        projected[curved] = _project_surface(a[curved], b[curved], c[curved])
    return projected * scale[:, None]


def _project_surface(a, b, c):
    # The nearest ray is y*(k, 1, exp(k)). Its normal is d*(1, 1-k, -exp(-k)).
    # Matching the first two coordinates gives y and d as functions of k.
    # Beyond |k|=45 the omitted normalized coordinates are below roundoff.
    cap = 45.0
    lo, hi = np.full_like(a, -cap), np.full_like(a, cap)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lo = np.maximum(lo, np.where(a > 0, 1 - b / a, -cap))
        lo = np.maximum(lo, np.where(b < 0, a / b, -cap))
        hi = np.minimum(hi, np.where(a < 0, 1 - b / a, cap))
        hi = np.minimum(hi, np.where(b > 0, a / b, cap))
    lo, hi = np.clip(lo, -cap, cap), np.clip(hi, -cap, cap)
    k = np.clip(np.zeros_like(a), lo, hi)
    # Newton solves y exp(k) - d exp(-k) = c within the y,d >= 0 bracket.
    # Scale both residual and derivative to avoid large exponentials.
    for _ in range(80):
        denom = k * (k - 1) + 1
        y = (b + (k - 1) * a) / denom
        d = (a - k * b) / denom
        dy = (a - (2 * k - 1) * y) / denom
        dd = (-b - (2 * k - 1) * d) / denom
        pos = np.exp(np.minimum(2 * k, 0))
        neg = np.exp(np.minimum(-2 * k, 0))
        residual = pos * y - neg * d - c * np.exp(-np.abs(k))
        derivative = pos * (y + dy) + neg * (d - dd)
        lo = np.where(residual < 0, k, lo)
        hi = np.where(residual >= 0, k, hi)
        step = np.divide(
            residual, derivative, out=np.zeros_like(k), where=derivative > 0
        )
        trial = k - step
        use_newton = (derivative > 0) & (trial >= lo) & (trial <= hi)
        new = np.where(use_newton, trial, (lo + hi) / 2)
        if np.all(np.abs(new - k) <= 2e-14 * (1 + np.abs(k))):
            k = new
            break
        k = new
    else:
        raise ArithmeticError("exponential cone projection did not converge")
    denom = k * (k - 1) + 1
    # Use the well-conditioned coordinate on either side of k=0.
    d = (a - k * b) / denom
    z = np.maximum(c + d * np.exp(-k), 0)
    y = np.maximum((b + (k - 1) * a) / denom, 0)
    y = np.where(k >= 0, z * np.exp(-k), y)
    z = np.where(k < 0, y * np.exp(k), z)
    x = k * y
    # The ray can be steeper than the finite numerical bracket.
    extreme = k <= -cap
    x = np.where(extreme, np.minimum(a, 0), x)
    y = np.where(extreme, np.maximum(b, 0), y)
    z = np.where(extreme, 0, z)
    return np.column_stack((x, y, z))
