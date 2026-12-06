"""Hypothesis strategies and synthetic CMDP builders for core library tests."""

from hypothesis import strategies as st
import numpy as np
from scipy import sparse
from scipy.special import rel_entr

from icu_sepsis_cmdp.core import Model, evaluate, trajectory_kl


def finite_floats(min_value: float, max_value: float):
    return st.floats(
        min_value=min_value,
        max_value=max_value,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    )


def nonneg_floats(max_value: float, *, min_positive: float = 1e-3):
    """Draw exact zero or a well-conditioned positive float."""
    return st.one_of(st.just(0.0), finite_floats(min_positive, max_value))


def make_model(
    states,
    actions,
    transitions,
    rewards,
    costs,
    d0,
    expert,
    *,
    gamma: float = 1.0,
) -> Model:
    """Construct a synthetic transient CMDP Model matching env_loader invariants."""
    n = len(d0)
    states_arr = np.asarray(states, dtype=int)
    transition = sparse.csr_matrix(transitions, dtype=float)
    origin = sparse.csr_matrix(
        (np.ones(len(states_arr)), (states_arr, np.arange(len(states_arr)))),
        shape=(n, len(states_arr)),
    )
    return Model(
        n=n,
        states=states_arr,
        actions=np.asarray(actions, dtype=int),
        edge_transition=transition,
        B=(origin - float(gamma) * transition.T).tocsc(),
        r=np.asarray(rewards, dtype=float),
        C=np.asarray(costs, dtype=float),
        d0=np.asarray(d0, dtype=float),
        gamma=float(gamma),
        expert=np.asarray(expert, dtype=float),
    )


def policy_from_logits(model: Model, logits) -> np.ndarray:
    """Compute per-state softmax policy while preserving -inf masked actions."""
    logits_arr = np.asarray(logits, dtype=float)
    policy = np.zeros_like(logits_arr, dtype=float)
    for state in range(model.n):
        mask = model.states == state
        local = logits_arr[mask]
        finite = np.isfinite(local)
        peak = local[finite].max()
        weights = np.where(finite, np.exp(local - peak), 0.0)
        policy[mask] = weights / weights.sum()
    return policy


def exp_cone_violation(x, y, z) -> np.ndarray:
    """Row-wise violation of the closed exponential cone y * exp(x / y) <= z."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    violation = np.maximum.reduce((np.zeros_like(x), -y, -z))
    mask_neg = (y > 0) & (x <= 0)
    with np.errstate(over="ignore", under="ignore"):
        violation[mask_neg] = np.maximum(
            violation[mask_neg],
            y[mask_neg] * np.exp(x[mask_neg] / y[mask_neg]) - z[mask_neg],
        )
    mask_pos = (y > 0) & (x > 0)
    violation[mask_pos] = np.maximum.reduce(
        (
            violation[mask_pos],
            y[mask_pos] - z[mask_pos],
            x[mask_pos] + rel_entr(y[mask_pos], np.maximum(y[mask_pos], z[mask_pos])),
        )
    )
    return np.maximum(violation, np.where(y <= 0, x, 0.0))


@st.composite
def absorbing_models(
    draw,
    *,
    min_states: int = 2,
    max_states: int = 4,
    min_actions: int = 1,
    max_actions: int = 3,
    require_branching: bool = True,
    allow_zero_prior: bool = False,
    allow_unreachable: bool = False,
    gamma: float | None = 1.0,
) -> Model:
    """Generate strictly absorbing tabular CMDPs with optional zero priors/unreachable states."""
    n = draw(st.integers(min_states, max_states))
    counts = [draw(st.integers(min_actions, max_actions)) for _ in range(n)]
    if require_branching and all(c == 1 for c in counts):
        counts[0] = max(2, min_actions)

    states: list[int] = []
    actions: list[int] = []
    for s, k in enumerate(counts):
        chosen = sorted(
            draw(
                st.lists(
                    st.integers(0, 24),
                    min_size=k,
                    max_size=k,
                    unique=True,
                )
            )
        )
        states.extend([s] * k)
        actions.extend(chosen)

    m = len(states)
    transitions = np.zeros((m, n), dtype=float)
    for e in range(m):
        weights = np.array([draw(nonneg_floats(1.0)) for _ in range(n)], dtype=float)
        exit_weight = draw(finite_floats(0.25, 1.0))
        total = float(weights.sum() + exit_weight)
        row = weights / total
        # Guarantee transient row sum <= 0.85 so every policy is well-conditioned absorbing.
        row_sum = float(row.sum())
        if row_sum > 0.85:
            row *= 0.85 / row_sum
        transitions[e] = row

    d0_weights = np.array(
        [draw(finite_floats(0.1, 1.0)) for _ in range(n)], dtype=float
    )
    if allow_unreachable and n >= 2:
        drop_mask = draw(st.lists(st.booleans(), min_size=n, max_size=n))
        anchor = draw(st.integers(0, n - 1))
        for s in range(n):
            if s != anchor and drop_mask[s]:
                d0_weights[s] = 0.0
    d0 = d0_weights / d0_weights.sum()

    expert = np.zeros(m, dtype=float)
    idx = 0
    for s, k in enumerate(counts):
        w = np.array([draw(finite_floats(0.1, 1.0)) for _ in range(k)], dtype=float)
        if allow_zero_prior and k >= 2:
            zero_flags = draw(st.lists(st.booleans(), min_size=k, max_size=k))
            keep = draw(st.integers(0, k - 1))
            for i in range(k):
                if i != keep and zero_flags[i]:
                    w[i] = 0.0
        expert[idx : idx + k] = w / w.sum()
        idx += k

    rewards = np.array([draw(nonneg_floats(1.0)) for _ in range(m)], dtype=float)
    costs = np.array(
        [[draw(nonneg_floats(2.0)) for _ in range(m)] for _ in range(2)],
        dtype=float,
    )
    discount = (
        float(gamma)
        if gamma is not None
        else draw(st.one_of(st.just(1.0), finite_floats(0.5, 0.99)))
    )
    return make_model(
        states, actions, transitions, rewards, costs, d0, expert, gamma=discount
    )


@st.composite
def policies_for(
    draw,
    model: Model,
    *,
    positive_only: bool = False,
    respect_expert_support: bool = False,
) -> np.ndarray:
    """Sample a valid normalized policy on model's safe edges."""
    policy = np.zeros_like(model.expert, dtype=float)
    for s in range(model.n):
        mask = model.states == s
        indices = np.flatnonzero(mask)
        if respect_expert_support:
            eligible = indices[model.expert[indices] > 0]
        else:
            eligible = indices
        weights = np.array(
            [draw(finite_floats(0.05, 1.0)) for _ in range(len(eligible))],
            dtype=float,
        )
        if not positive_only and len(eligible) >= 2:
            drop = draw(
                st.lists(st.booleans(), min_size=len(eligible), max_size=len(eligible))
            )
            keep = draw(st.integers(0, len(eligible) - 1))
            for i in range(len(eligible)):
                if i != keep and drop[i]:
                    weights[i] = 0.0
        policy[eligible] = weights / weights.sum()
    return policy


@st.composite
def feasible_lp_instances(
    draw,
    *,
    min_states: int = 2,
    max_states: int = 4,
    min_slack: float = 0.05,
    max_slack: float = 0.5,
    positive_budgets: bool = False,
    allow_unreachable: bool = False,
) -> tuple[Model, np.ndarray, np.ndarray]:
    """Construct an absorbing CMDP with a guaranteed feasible witness policy."""
    model = draw(
        absorbing_models(
            min_states=min_states,
            max_states=max_states,
            allow_unreachable=allow_unreachable,
            gamma=1.0,
        )
    )
    witness = draw(policies_for(model))
    ev = evaluate(model, witness)
    slack = np.array(
        [draw(finite_floats(min_slack, max_slack)) for _ in range(2)], dtype=float
    )
    budgets = ev.cost_returns + slack
    if positive_budgets:
        budgets = np.maximum(budgets, min_slack)
    return model, budgets, witness


@st.composite
def feasible_exp_instances(
    draw,
    *,
    min_states: int = 2,
    max_states: int = 4,
    allow_zero_prior: bool = False,
    allow_unreachable: bool = False,
) -> tuple[Model, np.ndarray, float, np.ndarray]:
    """Construct a strictly Slater-feasible trajectory-KL CMDP instance."""
    model = draw(
        absorbing_models(
            min_states=min_states,
            max_states=max_states,
            allow_zero_prior=allow_zero_prior,
            allow_unreachable=allow_unreachable,
            gamma=1.0,
        )
    )
    base = draw(policies_for(model, respect_expert_support=True))
    alpha = draw(finite_floats(0.25, 1.0))
    witness = (1.0 - alpha) * base + alpha * model.expert
    ev = evaluate(model, witness)
    kl_w = trajectory_kl(model, ev.edge_occupancy)
    clinical_slack = np.array(
        [draw(finite_floats(0.05, 0.5)) for _ in range(2)], dtype=float
    )
    kl_slack = draw(finite_floats(0.05, 1.0))
    budgets = ev.cost_returns + clinical_slack
    kl_budget = kl_w + kl_slack
    return model, budgets, kl_budget, witness


@st.composite
def moreau_cone_pairs(draw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate orthogonal primal/polar exponential-cone pairs with log scaling."""
    count = draw(st.integers(6, 20))
    ks = np.array([draw(finite_floats(-35.0, 35.0)) for _ in range(count)], dtype=float)
    ys = np.array(
        [draw(finite_floats(0.01, 1.0)) for _ in range(count)], dtype=float
    ) * np.exp(-np.maximum(ks, 0.0))
    ds = np.array(
        [draw(finite_floats(0.01, 1.0)) for _ in range(count)], dtype=float
    ) * np.exp(np.minimum(ks, 0.0))
    curved_p = np.column_stack((ks * ys, ys, ys * np.exp(ks)))
    curved_q = np.column_stack((ds, (1.0 - ks) * ds, -ds * np.exp(-ks)))

    # Append boundary face, interior, polar interior, and origin pairs.
    flat_x = draw(finite_floats(-5.0, 0.0))
    flat_z = draw(finite_floats(0.0, 5.0))
    flat_qy = draw(finite_floats(-5.0, 0.0))
    extra_p = np.array(
        [
            [flat_x, 0.0, flat_z],
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    extra_q = np.array(
        [
            [0.0, flat_qy, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    primal = np.vstack((curved_p, extra_p))
    polar = np.vstack((curved_q, extra_q))
    log_scale = draw(finite_floats(-10.0, 10.0))
    scale = np.full((len(primal), 1), 10.0**log_scale)
    return primal, polar, scale


@st.composite
def cone_points(
    draw, *, min_rows: int = 1, max_rows: int = 16, bound: float = 1e6
) -> np.ndarray:
    """Generate batches of finite 3D points including signed values and zeros."""
    rows = draw(st.integers(min_rows, max_rows))
    coord = st.one_of(
        st.just(0.0),
        finite_floats(-10.0, 10.0),
        finite_floats(-bound, bound),
    )
    data = [[draw(coord) for _ in range(3)] for _ in range(rows)]
    return np.asarray(data, dtype=float)
