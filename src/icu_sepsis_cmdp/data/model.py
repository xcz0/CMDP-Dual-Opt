"""Build a safe transient CMDP and report ICU-specific audit metrics."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .._types import BoolArray, FloatArray, IntArray, PathLike
from ..core import Model, action_levels
from .tables import SepsisTables, load_tables


@dataclass(frozen=True)
class LoadedSepsisModel:
    """The solver model alongside returns of the raw clinician and the loader audit."""

    model: Model
    raw_metrics: FloatArray
    audit: dict[str, Any]


HIGH_DOSE_LEVEL = 3
ACTION_SOURCE = (
    "https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/"
    "icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L106-L108"
)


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


@dataclass(frozen=True)
class _SafeClinicianPolicy:
    action_mask: BoolArray
    edge_probabilities: FloatArray
    retained_mass: FloatArray
    argmax_fallback_states: int


def _safe_clinician_policy(
    admissible: BoolArray, clinician: FloatArray, tau_hard: float
) -> _SafeClinicianPolicy:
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
    return _SafeClinicianPolicy(
        action_mask=safe,
        edge_probabilities=weights[safe],
        retained_mass=safe_mass,
        argmax_fallback_states=fallback_states,
    )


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


def _build_safe_model(
    tables: SepsisTables,
    safe_policy: _SafeClinicianPolicy,
    gamma: float,
    high_sofa: FloatArray,
    dose: FloatArray,
) -> tuple[Model, FloatArray]:
    """Build P_E, B, r and C with identical edge ordering."""
    n = len(tables.d0)
    states, actions = np.nonzero(safe_policy.action_mask)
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
        expert=safe_policy.edge_probabilities,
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
) -> LoadedSepsisModel:
    """Construct a safe, absorbing CMDP from pre-loaded ICU-Sepsis tables."""
    _validate_hyperparameters(gamma, tau_hard, tau_sofa, w_vp, w_iv)
    n, n_actions = tables.clinician.shape
    safe_policy = _safe_clinician_policy(tables.admissible, tables.clinician, tau_hard)

    matrix_start = perf_counter()
    levels_iv, levels_vp, dose = _dose_exposures(n_actions, w_vp, w_iv)
    high_sofa = (tables.sofa >= tau_sofa).astype(float)
    model, terminal_probability = _build_safe_model(
        tables, safe_policy, gamma, high_sofa, dose
    )
    matrix_s = perf_counter() - matrix_start

    layers, closed_states = _absorption_layers(
        model.edge_transition, model.states, terminal_probability, n
    )
    if gamma == 1 and closed_states:
        raise ValueError(
            f"undiscounted model admits nonabsorbing policies on {closed_states} states"
        )

    raw_metrics, unsafe_fraction = _raw_clinician_metrics(
        tables, gamma, high_sofa, dose, safe_policy.retained_mass
    )
    audit = {
        "metadata": tables.metadata,
        "model_matrix_s": matrix_s,
        **_model_counts(tables, model, high_sofa),
        "argmax_fallback_states": safe_policy.argmax_fallback_states,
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
    return LoadedSepsisModel(model, raw_metrics, audit)


def load_model(
    data_dir: PathLike = "data",
    gamma: float = 1.0,
    tau_hard: float = 0.01,
    tau_sofa: float = 10.0,
    w_vp: float = 1.0,
    w_iv: float = 0.5,
) -> LoadedSepsisModel:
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
