"""Load the official ICU-Sepsis CSV tables and build a safe, transient CMDP."""

from dataclasses import dataclass, field
import json
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


ACTION_SOURCE = (
    "https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/"
    "icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L106-L108"
)


@dataclass
class Model:
    """Transient CMDP with N states and M safe edges ordered by (state, action).

    edge_transition[e, s_next] is P_E (M × N); B is the flow matrix (N × M).
    r[e] is one-step survival reward. C[:, e] is high-SOFA steps followed
    by weighted high-dose steps. d0 is a state distribution; expert is an
    edge-indexed policy conditional on the safe action set.
    """

    n: int
    states: np.ndarray
    actions: np.ndarray
    edge_transition: sparse.csr_matrix
    B: sparse.csc_matrix
    r: np.ndarray
    C: np.ndarray
    d0: np.ndarray
    gamma: float
    expert: np.ndarray
    raw_metrics: np.ndarray | None = None
    audit: dict = field(default_factory=dict)


def action_levels(actions):
    """Decode the official action ID into (4-hour IV fluid, vasopressor) bins."""
    return np.divmod(actions, 5)


def _read_table(path: Path, shape: tuple[int] | tuple[int, int]):
    table = np.loadtxt(path, delimiter=",", ndmin=1 if len(shape) == 1 else 2)
    if table.shape != shape or not np.isfinite(table).all():
        raise ValueError(
            f"{path.name}: expected finite table of shape {shape}, got {table.shape}"
        )
    return table


def clinical_features(data_dir, n):
    """Read the official average SOFA and normalized cluster-center coordinates."""
    extras = Path(data_dir) / "extras"
    centers = _read_table(extras / "stateClusterCenters.csv", (n + 3, 47))
    sofa = _read_table(extras / "sofaScores.csv", (n + 3,))
    # The official RL table orders four binary, 32 normal and 11 log features.
    return sofa[:n], centers[:n, 9], centers[:n, 30]


def _admissible(path, total, n_actions):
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


def _absorption_layers(P, states, terminal_prob, n):
    """Remove states with no action that can stay in the candidate set surely."""
    # A nonempty fixed point supports a stationary nonabsorbing policy.
    removed = np.zeros(n, dtype=bool)
    exits = terminal_prob > 0
    positive = P.astype(bool)
    layers = 0
    while not removed.all():
        escape_possible = exits | (positive @ removed)
        remaining = np.bincount(states[~escape_possible], minlength=n) > 0
        if np.array_equal(remaining, ~removed):
            return layers, int(remaining.sum())
        removed = ~remaining
        layers += 1
    return layers, 0


def _validate_tables(table, d0, reward, clinician):
    """Check probability and outcome conventions and return the worst row-sum error."""
    n = len(clinician)
    transition_error = float(np.max(np.abs(table.sum(axis=2) - 1)))
    if table.min() < 0 or transition_error > 1e-9:
        raise ValueError("invalid transition probabilities")
    if (
        d0.min() < 0
        or not np.isclose(d0.sum(), 1, rtol=0, atol=1e-9)
        or np.any(d0[n:] != 0)
    ):
        raise ValueError("initial distribution must be normalized on transient states")
    if clinician.min() < 0 or not np.allclose(clinician.sum(1), 1, rtol=0, atol=1e-9):
        raise ValueError("invalid clinician action probabilities")
    expected_reward = np.zeros_like(reward)
    expected_reward[n + 1] = 1.0
    if not np.array_equal(reward, expected_reward):
        raise ValueError("expected unit arrival reward only at the survival state")
    if np.any(table[:n, :, -1] != 0) or not np.allclose(table[n:, :, -1], 1):
        raise ValueError("terminal sentinel must be reached only after an outcome")
    return transition_error


def _safe_clinician_policy(admissible, clinician, tau_hard):
    """Select safe actions and condition the clinician policy on their support."""
    safe = admissible & (clinician >= tau_hard)
    best = np.argmax(np.where(admissible, clinician, -np.inf), axis=1)
    fallback_states = int(np.count_nonzero(~safe.any(axis=1)))
    safe[np.arange(len(clinician)), best] = True

    weights = np.where(safe, clinician, 0.0)
    safe_mass = weights.sum(axis=1)
    # Keep the original mass for the audit. At zero mass the safe argmax gets probability one.
    no_mass = safe_mass == 0
    weights[no_mass, best[no_mass]] = 1.0
    weights /= np.where(no_mass, 1.0, safe_mass)[:, None]
    return safe, weights[safe], safe_mass, fallback_states


def _raw_clinician_metrics(table, clinician, gamma, d0, high_sofa, dose, safe_mass):
    """Evaluate the clinician on all published actions, including mean-imputed rows."""
    n = len(d0)
    transition = np.einsum("sa,sat->st", clinician, table[:n])
    flow = sparse.eye(n, format="csc") - gamma * sparse.csc_matrix(transition[:, :n].T)
    visits = splu(flow).solve(d0)
    metrics = np.array(
        [visits @ transition[:, n + 1], visits @ high_sofa, visits @ (clinician @ dose)]
    )
    unsafe_fraction = float(visits @ (1 - safe_mass) / visits.sum())
    return metrics, unsafe_fraction


@dataclass
class _Tables:
    metadata: dict
    transition: np.ndarray
    d0: np.ndarray
    clinician: np.ndarray
    sofa: np.ndarray
    admissible: np.ndarray
    transition_error: float


def _read_tables(root: Path) -> _Tables:
    metadata = json.loads((root / "metadata.json").read_text())
    total, n_actions = metadata["n_states"], metadata["n_actions"]
    n = total - 3
    if n <= 0 or n_actions != 25:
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
    return _Tables(
        metadata, table, d0[:n], clinician, sofa, admissible, transition_error
    )


def _build_safe_model(tables, safe, expert, gamma, high_sofa, dose):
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
        d0=tables.d0,
        gamma=gamma,
        expert=expert,
    )
    return model, selected[:, n : n + 2].sum(axis=1)


def load_model(
    data_dir="data", gamma=1.0, tau_hard=0.01, tau_sofa=10.0, w_vp=1.0, w_iv=0.5
):
    """Load ICU-Sepsis, audit the inputs, and discard terminal decision rows."""
    if not (0 < gamma <= 1 and 0 <= tau_hard <= 1):
        raise ValueError("gamma must lie in (0, 1] and tau_hard in [0, 1]")
    if not np.isfinite([tau_sofa, w_vp, w_iv]).all() or min(w_vp, w_iv) < 0:
        raise ValueError(
            "SOFA threshold and weights must be finite with nonnegative weights"
        )

    tables = _read_tables(Path(data_dir))
    n, n_actions = tables.clinician.shape
    safe, expert, safe_mass, fallback_states = _safe_clinician_policy(
        tables.admissible, tables.clinician, tau_hard
    )
    matrix_start = perf_counter()
    levels_iv, levels_vp = action_levels(np.arange(n_actions))
    if (levels_iv[3], levels_vp[3]) != (0, 3) or (levels_iv[15], levels_vp[15]) != (
        3,
        0,
    ):
        raise ValueError(
            "dose grid axes disagree with the official ICU-Sepsis encoding"
        )
    dose = w_iv * (levels_iv >= 3) + w_vp * (levels_vp >= 3)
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
        tables.transition,
        tables.clinician,
        gamma,
        tables.d0,
        high_sofa,
        dose,
        safe_mass,
    )
    model.audit = {
        "metadata": tables.metadata,
        "model_matrix_s": matrix_s,
        "n_transient": n,
        "n_actions": n_actions,
        "death_state": n,
        "survival_state": n + 1,
        "absorbing_state": n + 2,
        "safe_pairs": len(model.states),
        "admissible_pairs": int(tables.admissible.sum()),
        "argmax_fallback_states": fallback_states,
        "safe_actions_min": int(safe.sum(1).min()),
        "safe_actions_max": int(safe.sum(1).max()),
        "high_sofa_states": int(high_sofa.sum()),
        "max_transition_sum_error": tables.transition_error,
        "closed_safe_states": closed_states,
        "absorption_layers": layers,
        "raw_clinician_unsafe_action_fraction": unsafe_fraction,
        "action_mapping": "IV = action // 5, vasopressor = action % 5",
        "action_grid": [
            {
                "action": a,
                "iv_level": int(levels_iv[a]),
                "vp_level": int(levels_vp[a]),
                "weighted_exposure": float(dose[a]),
            }
            for a in range(n_actions)
        ],
        "action_source": ACTION_SOURCE,
        "gamma": gamma,
        "tau_hard": tau_hard,
        "tau_sofa": tau_sofa,
        "w_vp": w_vp,
        "w_iv": w_iv,
    }
    return model
