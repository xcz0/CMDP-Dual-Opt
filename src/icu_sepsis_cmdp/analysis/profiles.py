"""State and action profiles."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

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
) -> pd.DataFrame:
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
    edges = active & (counts[model.edge_states] > 1)
    states, actions = model.edge_states[edges], model.edge_actions[edges]
    iv, vp = action_levels(actions)
    reward, costs = ev.reward_q[edges], ev.cost_q[:, edges]
    return pd.DataFrame(
        dict(
            state=states,
            sofa=sofa_arr[states],
            mean_bp_z=mbp_arr[states],
            arterial_lactate_z=lactate_arr[states],
            action=actions,
            iv=iv,
            vp=vp,
            lp_prob=solution.policy[edges],
            expert_prob=model.reference_policy[edges],
            q_reward=reward,
            q_sofa=costs[0],
            q_dose=costs[1],
            q_adjusted=reward - result.budget_multipliers @ costs,
        )
    )


def state_action_profiles(
    model: Model,
    states: Sequence[int],
    policy: ArrayLike,
    evaluation: Evaluation,
    *,
    source: str,
    kl_budget: float | None = None,
) -> pd.DataFrame:
    """Extract full safe-action probabilities and state visits on focus states."""
    edges = np.isin(model.edge_states, states)
    selected, actions = model.edge_states[edges], model.edge_actions[edges]
    iv, vp = action_levels(actions)
    return pd.DataFrame(
        dict(
            source=source,
            kl_budget=np.nan if kl_budget is None else kl_budget,
            state=selected,
            action=actions,
            iv=iv,
            vp=vp,
            probability=np.asarray(policy)[edges],
            visits=evaluation.state_occupancy[selected],
        )
    )
