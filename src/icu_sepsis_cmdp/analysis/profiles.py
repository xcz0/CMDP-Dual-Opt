"""State and action profiles."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .._types import ArrayLike
from ..core import (
    OCCUPANCY_THRESHOLD,
    Evaluation,
    Model,
    action_levels,
    active_action_counts,
    evaluate,
)
from ..solvers import SolverResult


def mixing_state_profiles(
    model: Model,
    result: SolverResult,
    sofa: ArrayLike,
    mean_bp: ArrayLike,
    lactate: ArrayLike,
) -> list[dict[str, Any]]:
    """Extract physiological features, doses, and Q-values on active mixing edges."""
    solution = result.solutions.get("last")
    if solution is None or result.budget_multipliers is None:
        raise ValueError("result must contain policy, occupancy, and multipliers")
    sofa_arr = np.asarray(sofa, dtype=float)
    mbp_arr = np.asarray(mean_bp, dtype=float)
    lactate_arr = np.asarray(lactate, dtype=float)
    for name, arr in (
        ("sofa", sofa_arr),
        ("mean_bp", mbp_arr),
        ("lactate", lactate_arr),
    ):
        if arr.shape != (model.n_states,):
            raise ValueError(f"{name} must have one entry per transient state")

    ev = evaluate(model, solution.policy)
    active = solution.edge_occupancy > OCCUPANCY_THRESHOLD
    counts = active_action_counts(model, solution.edge_occupancy)
    rows: list[dict[str, Any]] = []
    for edge in np.flatnonzero(active & (counts[model.edge_states] > 1)):
        s, a = int(model.edge_states[edge]), int(model.edge_actions[edge])
        iv, vp = action_levels(a)
        qr = float(ev.reward_q[edge])
        q1, q2 = (float(v) for v in ev.cost_q[:, edge])
        rows.append(
            dict(
                state=s,
                sofa=float(sofa_arr[s]),
                mean_bp_z=float(mbp_arr[s]),
                arterial_lactate_z=float(lactate_arr[s]),
                action=a,
                iv=int(iv),
                vp=int(vp),
                lp_prob=float(solution.policy[edge]),
                expert_prob=float(model.reference_policy[edge]),
                q_reward=qr,
                q_sofa=q1,
                q_dose=q2,
                q_adjusted=float(qr - result.budget_multipliers @ [q1, q2]),
            )
        )
    return rows


def state_action_profiles(
    model: Model,
    states: Sequence[int],
    policy: ArrayLike,
    evaluation: Evaluation,
    *,
    source: str,
    kl_budget: float | None = None,
) -> list[dict[str, Any]]:
    """Extract full safe-action probabilities and state visits on focus states."""
    policy_arr = np.asarray(policy, dtype=float)
    rows: list[dict[str, Any]] = []
    for s in states:
        for edge in np.flatnonzero(model.edge_states == s):
            a = int(model.edge_actions[edge])
            iv, vp = action_levels(a)
            rows.append(
                dict(
                    source=source,
                    kl_budget=kl_budget,
                    state=int(s),
                    action=a,
                    iv=int(iv),
                    vp=int(vp),
                    probability=float(policy_arr[edge]),
                    visits=float(evaluation.state_occupancy[s]),
                )
            )
    return rows
