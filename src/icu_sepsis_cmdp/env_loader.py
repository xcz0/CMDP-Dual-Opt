"""Load the official ICU-Sepsis CSV tables and build a safe, transient CMDP."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ._types import BoolArray, FloatArray, IntArray, PathLike
from .core import ACTION_GRID_SIZE, Model, action_levels

N_TERMINAL_STATES = 3
N_ACTIONS = ACTION_GRID_SIZE * ACTION_GRID_SIZE
HIGH_DOSE_LEVEL = 3
PROBABILITY_TOL = 1e-9
CLUSTER_FEATURE_COUNT = 47
CLUSTER_MBP_COLUMN = 9
CLUSTER_LACTATE_COLUMN = 30

ACTION_SOURCE = (
    "https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/"
    "icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L106-L108"
)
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


def _absorption_layers(
    transition: sparse.csr_matrix,
    states: IntArray,
    terminal_prob: FloatArray,
    n: int,
) -> tuple[int, int]:
    """Remove states with no action that can stay in the candidate set surely."""
    # A nonempty fixed point supports a stationary nonabsorbing policy.
    removed = np.zeros(n, dtype=bool)
    exits = terminal_prob > 0
    positive = transition.astype(bool)
    layers = 0
    while not removed.all():
        escape_possible = exits | (positive @ removed)
        remaining = np.bincount(states[~escape_possible], minlength=n) > 0
        if np.array_equal(remaining, ~removed):
            return layers, int(remaining.sum())
        removed = ~remaining
        layers += 1
    return layers, 0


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


def _safe_clinician_policy(
    admissible: BoolArray, clinician: FloatArray, tau_hard: float
) -> tuple[BoolArray, FloatArray, FloatArray, int]:
    """Select safe actions and condition the clinician policy on their support."""
    safe = admissible & (clinician >= tau_hard)
    best = np.argmax(np.where(admissible, clinician, -np.inf), axis=1)
    fallback_states = int(np.count_nonzero(~safe.any(axis=1)))
    safe[np.arange(len(clinician)), best] = True

    weights = np.where(safe, clinician, 0.0)
    safe_mass = weights.sum(axis=1)
    # Keep original mass for audit; zero-mass rows fall back to safe argmax.
    no_mass = safe_mass == 0
    weights[no_mass, best[no_mass]] = 1.0
    weights /= np.where(no_mass, 1.0, safe_mass)[:, None]
    return safe, weights[safe], safe_mass, fallback_states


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


def _raw_clinician_metrics(
    tables: SepsisTables,
    gamma: float,
    high_sofa: FloatArray,
    dose: FloatArray,
    safe_mass: FloatArray,
) -> tuple[FloatArray, float]:
    """Evaluate the clinician on all published actions, including mean-imputed rows."""
    n = len(tables.d0)
    transition = np.einsum("sa,sat->st", tables.clinician, tables.transition[:n])
    flow = sparse.eye(n, format="csc") - gamma * sparse.csc_matrix(transition[:, :n].T)
    visits = np.asarray(splu(flow).solve(tables.d0), dtype=float)
    metrics = np.array(
        [
            visits @ transition[:, n + 1],
            visits @ high_sofa,
            visits @ (tables.clinician @ dose),
        ]
    )
    unsafe_fraction = float(visits @ (1 - safe_mass) / visits.sum())
    return metrics, unsafe_fraction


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


def _build_safe_model(
    tables: SepsisTables,
    safe: BoolArray,
    expert: FloatArray,
    gamma: float,
    high_sofa: FloatArray,
    dose: FloatArray,
) -> tuple[Model, FloatArray]:
    """Build P_E, B, r and C with identical edge ordering."""
    n = len(tables.d0)
    states, actions = np.nonzero(safe)
    selected = tables.transition[states, actions]
    edge_transition = sparse.csr_matrix(selected[:, :n])
    incidence = sparse.csc_matrix(
        (np.ones(len(states)), (states, np.arange(len(states)))), shape=(n, len(states))
    )
    model = Model(
        n=n,
        states=states,
        actions=actions,
        edge_transition=edge_transition,
        B=(incidence - gamma * edge_transition.T).tocsc(),
        r=selected[:, n + 1].copy(),
        C=np.stack([high_sofa[states], dose[actions]]),
        d0=tables.d0.copy(),
        gamma=gamma,
        expert=expert,
    )
    return model, selected[:, n : n + 2].sum(axis=1)


def _validate_hyperparameters(
    gamma: float, tau_hard: float, tau_sofa: float, w_vp: float, w_iv: float
) -> None:
    if not (0 < gamma <= 1 and 0 <= tau_hard <= 1):
        raise ValueError("gamma must lie in (0, 1] and tau_hard in [0, 1]")
    if not np.isfinite([tau_sofa, w_vp, w_iv]).all() or min(w_vp, w_iv) < 0:
        raise ValueError(
            "SOFA threshold and weights must be finite with nonnegative weights"
        )


def _dose_exposures(
    n_actions: int, w_vp: float, w_iv: float
) -> tuple[IntArray, IntArray, FloatArray]:
    """Decode the 5x5 action grid and compute weighted high-dose exposure per action."""
    levels_iv, levels_vp = action_levels(np.arange(n_actions))
    if (levels_iv[3], levels_vp[3]) != (0, 3) or (levels_iv[15], levels_vp[15]) != (
        3,
        0,
    ):
        raise ValueError(
            "dose grid axes disagree with the official ICU-Sepsis encoding"
        )
    dose = w_iv * (levels_iv >= HIGH_DOSE_LEVEL) + w_vp * (levels_vp >= HIGH_DOSE_LEVEL)
    return levels_iv, levels_vp, np.asarray(dose, dtype=float)


def _action_grid_audit(
    levels_iv: IntArray, levels_vp: IntArray, dose: FloatArray
) -> list[dict[str, int | float]]:
    return [
        {
            "action": action,
            "iv_level": int(levels_iv[action]),
            "vp_level": int(levels_vp[action]),
            "weighted_exposure": float(dose[action]),
        }
        for action in range(len(dose))
    ]


def _model_counts(
    tables: SepsisTables, model: Model, high_sofa: FloatArray
) -> dict[str, int]:
    n = model.n
    actions_per_state = np.bincount(model.states, minlength=n)
    return {
        "n_transient": n,
        "n_actions": tables.clinician.shape[1],
        "death_state": n,
        "survival_state": n + 1,
        "absorbing_state": n + 2,
        "safe_pairs": len(model.states),
        "admissible_pairs": int(tables.admissible.sum()),
        "safe_actions_min": int(actions_per_state.min()),
        "safe_actions_max": int(actions_per_state.max()),
        "high_sofa_states": int(high_sofa.sum()),
    }


def build_model(
    tables: SepsisTables,
    *,
    gamma: float = 1.0,
    tau_hard: float = 0.01,
    tau_sofa: float = 10.0,
    w_vp: float = 1.0,
    w_iv: float = 0.5,
) -> Model:
    """Construct a safe, absorbing CMDP from pre-loaded ICU-Sepsis tables."""
    _validate_hyperparameters(gamma, tau_hard, tau_sofa, w_vp, w_iv)
    n, n_actions = tables.clinician.shape
    safe, expert, safe_mass, fallback_states = _safe_clinician_policy(
        tables.admissible, tables.clinician, tau_hard
    )

    matrix_start = perf_counter()
    levels_iv, levels_vp, dose = _dose_exposures(n_actions, w_vp, w_iv)
    high_sofa = (tables.sofa >= tau_sofa).astype(float)
    model, terminal_probability = _build_safe_model(
        tables, safe, expert, gamma, high_sofa, dose
    )
    matrix_s = perf_counter() - matrix_start

    layers, closed_states = _absorption_layers(
        model.edge_transition, model.states, terminal_probability, n
    )
    if gamma == 1 and closed_states:
        raise ValueError(
            f"undiscounted model admits nonabsorbing policies on {closed_states} states"
        )

    model.raw_metrics, unsafe_fraction = _raw_clinician_metrics(
        tables, gamma, high_sofa, dose, safe_mass
    )
    model.audit = {
        "metadata": tables.metadata,
        "model_matrix_s": matrix_s,
        **_model_counts(tables, model, high_sofa),
        "argmax_fallback_states": fallback_states,
        "max_transition_sum_error": tables.transition_error,
        "closed_safe_states": closed_states,
        "absorption_layers": layers,
        "raw_clinician_unsafe_action_fraction": unsafe_fraction,
        "action_mapping": "IV = action // 5, vasopressor = action % 5",
        "action_grid": _action_grid_audit(levels_iv, levels_vp, dose),
        "action_source": ACTION_SOURCE,
        "gamma": gamma,
        "tau_hard": tau_hard,
        "tau_sofa": tau_sofa,
        "w_vp": w_vp,
        "w_iv": w_iv,
    }
    return model


def load_model(
    data_dir: PathLike = "data",
    gamma: float = 1.0,
    tau_hard: float = 0.01,
    tau_sofa: float = 10.0,
    w_vp: float = 1.0,
    w_iv: float = 0.5,
) -> Model:
    """Load ICU-Sepsis, audit the inputs, and discard terminal decision rows."""
    _validate_hyperparameters(gamma, tau_hard, tau_sofa, w_vp, w_iv)
    return build_model(
        load_tables(data_dir),
        gamma=gamma,
        tau_hard=tau_hard,
        tau_sofa=tau_sofa,
        w_vp=w_vp,
        w_iv=w_iv,
    )
