"""Property-based tests for batched 3D exponential-cone Euclidean projection."""

import numpy as np
import pytest
from hypothesis import given
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.solvers.exp import project_exp_cone
from tests.strategies import (
    cone_points,
    exp_cone_violation,
    finite_floats,
    moreau_cone_pairs,
)


@given(moreau_cone_pairs())
def test_project_exp_cone_moreau_orthogonal_pairs(pair):
    primal, polar, scale = pair
    points = (primal + polar) * scale
    projected = project_exp_cone(points)
    assert_allclose(projected / scale, primal, atol=1e-11)


def test_project_exp_cone_extreme_rays_and_faces():
    primal = np.array(
        [
            [-80.0, 1.0, np.exp(-80.0)],
            [80.0 * np.exp(-80.0), np.exp(-80.0), 1.0],
            [0.0, 1.0, 2.0],
            [-2.0, 0.0, 0.0],
            [-1.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    polar = np.array(
        [
            [np.exp(-80.0), 81.0 * np.exp(-80.0), -1.0],
            [1.0, -79.0, -np.exp(-80.0)],
            [0.0, 0.0, 0.0],
            [0.0, -3.0, -2.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    for scale in (1e-12, 1.0, 1e12):
        assert_allclose(
            project_exp_cone((primal + polar) * scale) / scale,
            primal,
            atol=3e-13,
        )


def test_project_exp_cone_subnormal_newton_derivative():
    points = np.array([[1e-310, 0.0, 1.0], [0.0, 1e-310, -1.0]])
    with np.errstate(over="raise"):
        projected = project_exp_cone(points)
    assert_allclose(projected, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], atol=1e-14)


@given(cone_points(min_rows=1, max_rows=16, bound=1e6))
def test_project_exp_cone_kkt_geometry(points):
    proj = project_exp_cone(points)
    polar = points - proj
    row_scales = np.maximum(1.0, np.max(np.abs(points), axis=1))

    primal_viol = exp_cone_violation(proj[:, 0], proj[:, 1], proj[:, 2])
    assert np.all(primal_viol <= 1e-9 * row_scales)

    # K_exp^* = cl{(u, v, w) : u < 0, -u exp(v/u) <= e w}; K_exp^o = -K_exp^*,
    # so (q_x, q_y, q_z) in K_exp^o iff (q_y, q_x, -e q_z) in K_exp.
    polar_viol = exp_cone_violation(polar[:, 1], polar[:, 0], -np.e * polar[:, 2])
    assert np.all(polar_viol <= 1e-9 * row_scales)

    dots = np.abs(np.sum(proj * polar, axis=1))
    assert np.all(dots <= 1e-9 * (row_scales**2))

    idempotent = project_exp_cone(proj)
    assert np.all(np.max(np.abs(idempotent - proj), axis=1) <= 1e-9 * row_scales)


@given(
    cone_points(min_rows=1, max_rows=8, bound=1e4),
    finite_floats(1e-4, 1e4),
)
def test_project_exp_cone_positive_homogeneity(points, alpha):
    scaled = project_exp_cone(alpha * points)
    expected = alpha * project_exp_cone(points)
    row_scales = np.maximum(1.0, np.max(np.abs(expected), axis=1))
    assert np.all(np.max(np.abs(scaled - expected), axis=1) <= 1e-9 * row_scales)


@given(cone_points(min_rows=2, max_rows=10, bound=1e5))
def test_project_exp_cone_non_expansiveness(points):
    proj = project_exp_cone(points)
    u, v = points[:-1], points[1:]
    pu, pv = proj[:-1], proj[1:]
    dist_proj = np.linalg.norm(pu - pv, axis=1)
    dist_orig = np.linalg.norm(u - v, axis=1)
    scale = 1.0 + np.linalg.norm(u, axis=1) + np.linalg.norm(v, axis=1)
    assert np.all(dist_proj <= dist_orig + 1e-8 * scale)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1.0, 2.0, 3.0]),
        np.zeros((2, 2)),
        np.array([[0.0, np.nan, 1.0]]),
        np.array([[0.0, np.inf, 1.0]]),
    ],
)
def test_project_exp_cone_invalid_inputs(bad):
    with pytest.raises(ValueError, match="exponential-cone"):
        project_exp_cone(bad)
