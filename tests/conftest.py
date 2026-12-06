"""Shared pytest fixtures and Hypothesis profile configuration."""

import json
import os

from hypothesis import HealthCheck, settings
import numpy as np
import pytest

from tests.strategies import make_model

settings.register_profile(
    "default",
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "thorough",
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "ci",
    max_examples=50,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "default"))


@pytest.fixture
def one_step_model():
    """Two-state, five-edge model where state 1 is unreachable."""
    return make_model(
        [0, 0, 0, 1, 1],
        [0, 3, 15, 2, 5],
        np.zeros((5, 2)),
        [0.1, 0.7, 0.9, 0.2, 0.4],
        [[0, 1, 0, 0, 1], [0, 0, 1, 0, 1]],
        [1.0, 0.0],
        [0.4, 0.3, 0.3, 0.25, 0.75],
    )


@pytest.fixture
def sequential_model():
    """Two-state, four-edge multi-step model with state-dependent visits."""
    return make_model(
        [0, 0, 1, 1],
        [0, 3, 0, 3],
        [[0, 0.8], [0, 0.1], [0, 0.3], [0, 0]],
        [0.05, 0.6, 0.3, 0.9],
        [[0, 1, 1, 0], [1, 0, 0, 1]],
        [1.0, 0.0],
        [0.6, 0.4, 0.3, 0.7],
    )


@pytest.fixture
def binary_model():
    """Single-state, two-action zero-cost model for analytic KL checks."""
    return make_model(
        [0, 0],
        [0, 1],
        [[0], [0]],
        [0.0, 1.0],
        [[0, 0], [0, 0]],
        [1.0],
        [0.5, 0.5],
    )


@pytest.fixture
def two_state_model():
    """Two-state, four-edge model with two reachable states."""
    return make_model(
        [0, 0, 1, 1],
        [0, 3, 0, 3],
        np.zeros((4, 2)),
        [0.1, 0.9, 0.2, 0.7],
        [[1, 0, 0, 0], [0, 0, 1, 0]],
        [0.25, 0.75],
        [0.8, 0.2, 0.8, 0.2],
    )


@pytest.fixture
def make_loader_dir(tmp_path):
    """Return a factory creating synthetic ICU-Sepsis CSV/JSON/TXT fixture dirs."""
    counter = 0

    def _write(*, second_state_probabilities=(0.985, 0.006, 0.009)):
        nonlocal counter
        root = tmp_path / f"fixture_{counter}"
        counter += 1
        root.mkdir(parents=True, exist_ok=True)
        (root / "extras").mkdir(exist_ok=True)
        (root / "metadata.json").write_text(
            json.dumps({"n_states": 5, "n_actions": 25})
        )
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
        centers = np.zeros((5, 47))
        centers[:2, 9] = [-0.4, 0.2]
        centers[:2, 30] = [1.1, -0.3]
        for filename, data in (
            ("transitionFunction.csv", tx.reshape(-1, 5)),
            ("rewardFunction.csv", [[0, 0, 0, 1, 0]]),
            ("initialStateDistribution.csv", [[0.6, 0.4, 0, 0, 0]]),
            ("expertPolicy.csv", expert),
            ("extras/sofaScores.csv", [[10, 9, 0, 0, 0]]),
            ("extras/stateClusterCenters.csv", centers),
        ):
            np.savetxt(root / filename, data, delimiter=",")
        return root, tx

    return _write
