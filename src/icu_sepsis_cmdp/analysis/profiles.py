"""State and action profiles."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._types import FloatArray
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
    sofa: FloatArray,
    mean_bp: FloatArray,
    lactate: FloatArray,
) -> pd.DataFrame:
    """Extract physiological features, doses, and Q-values on active mixing edges."""
    solution = result.last_solution
    assert result.budget_multipliers is not None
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
            sofa=sofa[states],
            mean_bp_z=mean_bp[states],
            arterial_lactate_z=lactate[states],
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
    policy: FloatArray,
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
            probability=policy[edges],
            visits=evaluation.state_occupancy[selected],
        )
    )
