"""Read and validate the official ICU-Sepsis tables."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._types import BoolArray, FloatArray, PathLike
from ..core import ACTION_GRID_SIZE

N_TERMINAL_STATES = 3
N_ACTIONS = ACTION_GRID_SIZE * ACTION_GRID_SIZE
PROBABILITY_TOL = 1e-9
CLUSTER_FEATURE_COUNT = 47
CLUSTER_MBP_COLUMN = 9
CLUSTER_LACTATE_COLUMN = 30
FEATURE_SOURCE = (
    "https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/"
    "icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L17-L35"
)


def _read_table(path: Path, shape: tuple[int] | tuple[int, int]) -> FloatArray:
    table = np.loadtxt(path, delimiter=",", ndmin=1 if len(shape) == 1 else 2)
    if table.shape != shape or not np.isfinite(table).all():
        raise ValueError(
            f"{path.name}: expected finite table of shape {shape}, got {table.shape}"
        )
    return np.asarray(table, dtype=float)


def clinical_features(
    data_dir: PathLike, n: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Read the official average SOFA and normalized cluster-center coordinates."""
    extras = Path(data_dir) / "extras"
    centers = _read_table(
        extras / "stateClusterCenters.csv",
        (n + N_TERMINAL_STATES, CLUSTER_FEATURE_COUNT),
    )
    sofa = _read_table(extras / "sofaScores.csv", (n + N_TERMINAL_STATES,))
    # The official RL table orders four binary, 32 normal, and 11 log features.
    return (
        sofa[:n],
        centers[:n, CLUSTER_MBP_COLUMN],
        centers[:n, CLUSTER_LACTATE_COLUMN],
    )


def _admissible(path: Path, total: int, n_actions: int) -> BoolArray:
    rows = [list(map(int, line.split())) for line in path.read_text().splitlines()]
    if len(rows) != total + 1 or len(rows[0]) != total:
        raise ValueError(f"{path}: malformed counts or number of action lists")
    mask = np.zeros((total, n_actions), dtype=bool)
    for s, (count, actions) in enumerate(zip(rows[0], rows[1:], strict=True)):
        if (
            count != len(actions)
            or count == 0
            or len(set(actions)) != count
            or min(actions) < 0
            or max(actions) >= n_actions
        ):
            raise ValueError(f"{path}: invalid admissible actions at state {s}")
        mask[s, actions] = True
    return mask


def _validate_tables(
    table: FloatArray, d0: FloatArray, reward: FloatArray, clinician: FloatArray
) -> float:
    """Check probability and outcome conventions and return the worst row-sum error."""
    n = len(clinician)
    transition_error = float(np.max(np.abs(table.sum(axis=2) - 1)))
    if table.min() < 0 or transition_error > PROBABILITY_TOL:
        raise ValueError("invalid transition probabilities")
    if (
        d0.min() < 0
        or not np.isclose(d0.sum(), 1, rtol=0, atol=PROBABILITY_TOL)
        or np.any(d0[n:] != 0)
    ):
        raise ValueError("initial distribution must be normalized on transient states")
    if clinician.min() < 0 or not np.allclose(
        clinician.sum(1), 1, rtol=0, atol=PROBABILITY_TOL
    ):
        raise ValueError("invalid clinician action probabilities")
    expected_reward = np.zeros_like(reward)
    expected_reward[n + 1] = 1.0
    if not np.array_equal(reward, expected_reward):
        raise ValueError("expected unit arrival reward only at the survival state")
    if np.any(table[:n, :, -1] != 0) or not np.allclose(table[n:, :, -1], 1):
        raise ValueError("terminal sentinel must be reached only after an outcome")
    return transition_error


@dataclass(frozen=True)
class SepsisTables:
    """Validated official ICU-Sepsis tabular arrays reusable across model variants."""

    metadata: dict[str, Any]
    transition: FloatArray
    d0: FloatArray
    clinician: FloatArray
    sofa: FloatArray
    admissible: BoolArray
    transition_error: float


def load_tables(data_dir: PathLike = "data") -> SepsisTables:
    """Read and validate the official ICU-Sepsis metadata and tabular inputs once."""
    root = Path(data_dir)
    metadata = json.loads((root / "metadata.json").read_text())
    total, n_actions = metadata["n_states"], metadata["n_actions"]
    n = total - N_TERMINAL_STATES
    if n <= 0 or n_actions != N_ACTIONS:
        raise ValueError(
            "expected transient states, three terminal rows and a 5x5 action grid"
        )
    d0 = _read_table(root / "initialStateDistribution.csv", (total,))
    reward = _read_table(root / "rewardFunction.csv", (total,))
    clinician = _read_table(root / "expertPolicy.csv", (total, n_actions))[:n]
    sofa = _read_table(root / "extras/sofaScores.csv", (total,))[:n]
    admissible = _admissible(root / "extras/admissibleActions.txt", total, n_actions)[
        :n
    ]
    rows = _read_table(root / "transitionFunction.csv", (total * n_actions, total))
    table = rows.reshape(total, n_actions, total)
    transition_error = _validate_tables(table, d0, reward, clinician)
    return SepsisTables(
        metadata, table, d0[:n], clinician, sofa, admissible, transition_error
    )
