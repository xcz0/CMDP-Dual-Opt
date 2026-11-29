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
    """One edge per safe state-action pair, ordered by state then action."""

    n: int
    states: np.ndarray
    actions: np.ndarray
    P: sparse.csr_matrix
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


def _read_table(path, shape):
    table = np.loadtxt(path, delimiter=",", ndmin=len(shape))
    if table.shape != shape or not np.isfinite(table).all():
        raise ValueError(f"{path.name}: expected finite table of shape {shape}, got {table.shape}")
    return table


def clinical_features(data_dir, n):
    """Read the official average SOFA and normalized cluster-center coordinates."""
    extras = Path(data_dir) / "extras"
    centers = _read_table(extras / "stateClusterCenters.csv", (n+3, 47))
    sofa = _read_table(extras / "sofaScores.csv", (n+3,))
    # The official RL table orders four binary, 32 normal and 11 log features.
    return sofa[:n], centers[:n, 9], centers[:n, 30]


def _admissible(path, total, n_actions):
    rows = [list(map(int, line.split())) for line in path.read_text().splitlines()]
    if len(rows) != total + 1 or len(rows[0]) != total:
        raise ValueError(f"{path}: malformed counts or number of action lists")
    mask = np.zeros((total, n_actions), dtype=bool)
    for s, (count, actions) in enumerate(zip(rows[0], rows[1:], strict=True)):
        if (count != len(actions) or count == 0 or len(set(actions)) != count
                or min(actions) < 0 or max(actions) >= n_actions):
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


def load_model(data_dir="data", gamma=1.0, tau_hard=0.01, tau_sofa=10.0,
               w_vp=1.0, w_iv=0.5):
    """Load ICU-Sepsis, audit the inputs, and discard terminal decision rows."""
    if not (0 < gamma <= 1 and 0 <= tau_hard <= 1):
        raise ValueError("gamma must lie in (0, 1] and tau_hard in [0, 1]")
    if not np.isfinite([tau_sofa, w_vp, w_iv]).all() or min(w_vp, w_iv) < 0:
        raise ValueError("SOFA threshold and weights must be finite with nonnegative weights")

    root = Path(data_dir)
    metadata = json.loads((root / "metadata.json").read_text())
    total, n_actions = metadata["n_states"], metadata["n_actions"]
    n = total - 3
    if n <= 0 or n_actions != 25:
        raise ValueError("expected transient states, three terminal rows and a 5x5 action grid")
    d0 = _read_table(root / "initialStateDistribution.csv", (total,))
    reward = _read_table(root / "rewardFunction.csv", (total,))
    expert_full = _read_table(root / "expertPolicy.csv", (total, n_actions))[:n]
    sofa = _read_table(root / "extras/sofaScores.csv", (total,))[:n]
    adm = _admissible(root / "extras/admissibleActions.txt", total, n_actions)[:n]
    rows = _read_table(root / "transitionFunction.csv", (total * n_actions, total))
    transition_error = float(np.max(np.abs(rows.sum(axis=1) - 1)))
    if rows.min() < 0 or transition_error > 1e-9:
        raise ValueError("invalid transition probabilities")
    if (d0.min() < 0 or not np.isclose(d0.sum(), 1, rtol=0, atol=1e-9)
            or np.any(d0[n:] != 0)):
        raise ValueError("initial distribution must be normalized on transient states")
    if expert_full.min() < 0 or not np.allclose(expert_full.sum(1), 1, rtol=0, atol=1e-9):
        raise ValueError("invalid clinician action probabilities")
    expected_reward = np.zeros(total)
    expected_reward[n + 1] = 1.0
    if not np.array_equal(reward, expected_reward):
        raise ValueError("expected unit arrival reward only at the survival state")
    table = rows.reshape(total, n_actions, total)
    if np.any(table[:n, :, -1] != 0) or not np.allclose(table[n:, :, -1], 1):
        raise ValueError("terminal sentinel must be reached only after an outcome")
    d0 = d0[:n]
    safe = adm & (expert_full >= tau_hard)
    best = np.argmax(np.where(adm, expert_full, -np.inf), axis=1)
    fallback_states = int(np.count_nonzero(~safe.any(axis=1)))
    safe[np.arange(n), best] = True
    states, actions = np.nonzero(safe)
    matrix_start = perf_counter()
    selected = table[states, actions]
    P = sparse.csr_matrix(selected[:, :n])
    levels_iv, levels_vp = action_levels(np.arange(n_actions))
    if ((levels_iv[3], levels_vp[3]) != (0, 3)
            or (levels_iv[15], levels_vp[15]) != (3, 0)):
        raise ValueError("dose grid axes disagree with the official ICU-Sepsis encoding")
    dose = w_iv * (levels_iv >= 3) + w_vp * (levels_vp >= 3)
    high_sofa = (sofa >= tau_sofa).astype(float)
    C = np.stack([high_sofa[states], dose[actions]])
    r = selected[:, n + 1].copy()
    incidence = sparse.csc_matrix((np.ones(len(states)), (states, np.arange(len(states)))),
                                  shape=(n, len(states)))
    B = (incidence - gamma * P.T).tocsc()
    matrix_s = perf_counter() - matrix_start
    safe_mass = np.sum(expert_full * safe, axis=1)
    # A state with no clinician mass on admissible actions uses its safe argmax.
    expert = np.divide(expert_full[states, actions], safe_mass[states],
                       out=np.zeros(len(states)), where=safe_mass[states] > 0)
    no_mass = safe_mass[states] == 0
    expert[no_mass] = (actions[no_mass] == best[states[no_mass]])

    layers, closed_states = _absorption_layers(P, states, selected[:, n:n+2].sum(1), n)
    if gamma == 1 and closed_states:
        raise ValueError(f"undiscounted model admits nonabsorbing policies on {closed_states} states")

    # Evaluate the original clinician on all published actions, including those
    # with the benchmark's mean-imputed transition rows.
    clinician_transition = np.einsum("sa,sat->st", expert_full, table[:n])
    clinician_lu = splu(sparse.eye(n, format="csc") -
                        gamma * sparse.csc_matrix(clinician_transition[:, :n].T))
    visits = clinician_lu.solve(d0)
    raw_metrics = np.array([visits @ clinician_transition[:, n + 1],
                            visits @ high_sofa, visits @ (expert_full @ dose)])
    audit = {
        "metadata": metadata, "model_matrix_s": matrix_s, "n_transient": n, "n_actions": n_actions,
        "death_state": n, "survival_state": n + 1, "absorbing_state": n + 2,
        "safe_pairs": len(states), "admissible_pairs": int(adm.sum()),
        "argmax_fallback_states": fallback_states,
        "safe_actions_min": int(safe.sum(1).min()), "safe_actions_max": int(safe.sum(1).max()),
        "high_sofa_states": int(high_sofa.sum()), "max_transition_sum_error": transition_error,
        "closed_safe_states": closed_states, "absorption_layers": layers,
        "raw_clinician_unsafe_action_fraction": float(visits @ (1 - safe_mass) / visits.sum()),
        "action_mapping": "IV = action // 5, vasopressor = action % 5",
        "action_grid": [
            {"action": a, "iv_level": int(levels_iv[a]), "vp_level": int(levels_vp[a]),
             "weighted_exposure": float(dose[a])} for a in range(n_actions)
        ],
        "action_source": ACTION_SOURCE, "gamma": gamma, "tau_hard": tau_hard,
        "tau_sofa": tau_sofa, "w_vp": w_vp, "w_iv": w_iv,
    }
    return Model(n, states, actions, P, B, r, C, d0, gamma, expert, raw_metrics, audit)
