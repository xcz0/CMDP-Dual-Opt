"""Policy-space iteration, occupancy averaging, and checkpoint recovery."""

from collections.abc import Iterable

import numpy as np

from .._types import BoolArray, FloatArray
from ..core import (
    Evaluation,
    Model,
    evaluate,
    recover_policy,
    state_softmax,
    trajectory_kl,
)
from ..core.evaluation import _evaluate_normalized
from .base import Checkpoint, iterate_metrics, PolicySolution, RunTimer, SolverResult

_LP_ZERO_PRIOR_EPS = 1e-12


def project_multipliers(
    multipliers: FloatArray,
    step: float | FloatArray,
    costs: FloatArray,
    budgets: FloatArray,
    scale: float | FloatArray = 1.0,
) -> FloatArray:
    """Perform one projected dual ascent step on nonnegative budget multipliers."""
    scaled_violation = (costs - budgets) / scale
    return np.maximum(0.0, multipliers + step * scaled_violation)


def mirror_increment(
    model: Model,
    ev: Evaluation,
    logits: FloatArray,
    prices: FloatArray,
    eta: float,
    tau: float,
    active: BoolArray,
    log_reference: FloatArray,
    *,
    entropy: bool = False,
) -> FloatArray:
    """Put the current action penalty in the prox and future penalty in Q."""
    future = ev.entropy_value if entropy else ev.kl_value
    assert future is not None
    q = ev.reward_q - prices[:2] @ ev.cost_q
    q += (tau if entropy else -tau) * (model.edge_transition @ future)
    delta = np.zeros_like(q)
    delta[active] = (
        eta / (1 + eta * tau) * (q[active] + tau * (log_reference - logits[active]))
    )
    return delta


def _initial_logits(model: Model, *, with_kl: bool) -> FloatArray:
    # LP mirror steps may explore zero-prior edges; finite path KL excludes them.
    logits = np.log(np.where(model.expert > 0, model.expert, _LP_ZERO_PRIOR_EPS))
    if with_kl:
        logits[model.expert == 0] = -np.inf
    return logits


def _validate_checkpoints(checkpoints: Iterable[int], max_iter: int) -> set[int]:
    milestones = set(checkpoints) | {max_iter}
    if any(
        not isinstance(k, (int, np.integer)) or not 0 <= k <= max_iter
        for k in milestones
    ):
        raise ValueError(
            "checkpoint indices must be integers between zero and max_iter"
        )
    return {int(k) for k in milestones}


class PolicyRun:
    """Record outer iterates and recover averaged policies at requested checkpoints."""

    def __init__(
        self,
        model: Model,
        budgets: FloatArray,
        max_iter: int,
        log_every: int,
        checkpoints: Iterable[int] = (),
        *,
        average: bool = False,
        with_kl: bool = False,
        with_entropy: bool = False,
    ) -> None:
        self.timer = RunTimer()
        self.model = model
        self.with_kl = with_kl
        self.with_entropy = with_entropy

        self.logits: FloatArray = _initial_logits(model, with_kl=with_kl)
        self.policy: FloatArray = state_softmax(model, self.logits)
        self.evaluation: Evaluation = evaluate(
            model, self.policy, with_kl=with_kl, with_entropy=with_entropy
        )

        self.milestones: set[int] = _validate_checkpoints(checkpoints, max_iter)
        self.logged: set[int] = set(range(0, max_iter + 1, log_every)) | self.milestones
        self.mu_sum: FloatArray | None = np.zeros_like(self.logits) if average else None
        self.half_steps: set[int] = (
            {k // 2 for k in self.logged} if self.mu_sum is not None else set()
        )
        self.prefixes: dict[int, FloatArray] = {}
        self.trace: list[Checkpoint] = []
        self.timer.finish_init()

        self.record(0, 0, np.zeros(len(budgets)))

    def advantage(
        self, budget_multipliers: FloatArray, evaluation: Evaluation | None = None
    ) -> FloatArray:
        """Compute Lagrangian advantage A(s, a) = Q_L(s, a) - V_L(s)."""
        if evaluation is None:
            evaluation = self.evaluation
        lagrangian_q = evaluation.reward_q - budget_multipliers @ evaluation.cost_q
        lagrangian_value = (
            evaluation.reward_value - budget_multipliers @ evaluation.cost_values
        )
        return lagrangian_q - lagrangian_value[self.model.states]

    def advance(self, logit_step: FloatArray) -> None:
        """Apply a logit increment and re-evaluate the resulting softmax policy."""
        self.logits += logit_step
        self.policy = state_softmax(self.model, self.logits)
        self.evaluation = _evaluate_normalized(
            self.model,
            self.policy,
            with_kl=self.with_kl,
            with_entropy=self.with_entropy,
        )

    def record(
        self,
        iteration: int,
        updates: int,
        prices: FloatArray,
        *,
        path_kl: float | None = None,
        input_prices: FloatArray | None = None,
        evaluations: int | None = None,
    ) -> None:
        """Accumulate occupancy sums and record logged checkpoint diagnostics."""
        evaluation = self.evaluation
        if self.mu_sum is not None:
            if iteration > 0:
                self.mu_sum += evaluation.edge_occupancy
            if iteration in self.half_steps:
                self.prefixes[iteration] = self.mu_sum.copy()
        if iteration not in self.logged:
            return

        tick, core_s = self.timer.begin_diagnostic()
        if self.with_kl and path_kl is None:
            path_kl = trajectory_kl(self.model, evaluation.edge_occupancy)
        variants = {"last": iterate_metrics(evaluation.returns, path_kl)}
        save = iteration in self.milestones
        solutions = (
            {"last": PolicySolution(self.policy, evaluation.edge_occupancy)}
            if save
            else {}
        )
        if self.mu_sum is not None:
            halfway = iteration // 2
            average = (
                self.mu_sum / iteration if iteration else evaluation.edge_occupancy
            )
            tail = (
                (self.mu_sum - self.prefixes[halfway]) / (iteration - halfway)
                if iteration
                else evaluation.edge_occupancy
            )
            for variant, occupancy in (("avg", average), ("tail", tail)):
                returns = np.r_[self.model.r @ occupancy, self.model.C @ occupancy]
                kl = trajectory_kl(self.model, occupancy) if self.with_kl else None
                variants[variant] = iterate_metrics(returns, kl)
                if save:
                    solutions[variant] = PolicySolution(
                        recover_policy(self.model, occupancy), occupancy
                    )

        self.trace.append(
            Checkpoint(
                iteration=iteration,
                updates=updates,
                evaluations=1 + updates if evaluations is None else evaluations,
                input_prices=input_prices.copy() if input_prices is not None else None,
                prices=prices.copy(),
                variants=variants,
                solutions=solutions,
                timing=self.timer.end_diagnostic(tick, core_s),
            )
        )

    def result(self) -> SolverResult:
        return SolverResult.from_trace(
            "iteration_limit",
            self.trace,
            {"policy_evaluations": self.trace[-1].evaluations},
        )
