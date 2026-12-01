"""Policy-space iteration, occupancy averaging, and checkpoint recovery."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from .._types import FloatArray
from ..core.evaluation import Evaluation, evaluate, recover_policy, state_softmax
from ..core.kl import trajectory_kl
from ..core.model import Model
from .base import RunTimer, SolverResult, trace_row

_LP_ZERO_PRIOR_EPS = 1e-12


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
    ) -> None:
        self.timer = RunTimer()
        self.model = model
        self.budgets = budgets
        self.with_kl = with_kl

        self.logits: FloatArray = _initial_logits(model, with_kl=with_kl)
        self.policy: FloatArray = state_softmax(model, self.logits)
        self.evaluation: Evaluation = evaluate(model, self.policy, with_kl=with_kl)

        self.milestones: set[int] = _validate_checkpoints(checkpoints, max_iter)
        self.logged: set[int] = set(range(0, max_iter + 1, log_every)) | self.milestones
        self.mu_sum: FloatArray | None = np.zeros_like(self.logits) if average else None
        self.half_steps: set[int] = (
            {k // 2 for k in self.logged} if self.mu_sum is not None else set()
        )
        self.prefixes: dict[int, FloatArray] = {}
        self.average_edge_occupancy: FloatArray | None = None
        self.tail_edge_occupancy: FloatArray | None = None
        self.trace: list[dict[str, Any]] = []
        self.checkpoints: dict[int, dict[str, FloatArray]] = {}
        self.timer.finish_init()

        self.record(0, 0, np.zeros(len(budgets)))

    def advantage(self, budget_multipliers: FloatArray) -> FloatArray:
        """Compute Lagrangian advantage A(s, a) = Q_L(s, a) - V_L(s)."""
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
        self.evaluation = evaluate(self.model, self.policy, with_kl=self.with_kl)

    def record(
        self, iteration: int, updates: int, prices: FloatArray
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
        row = trace_row(
            iteration, self.timer.start, evaluation.returns, prices, self.budgets
        )
        if self.with_kl:
            row["trajectory_kl"] = trajectory_kl(self.model, evaluation.edge_occupancy)
            row["violation_kl"] = row["trajectory_kl"] - self.budgets[2]
        row.update(evaluations=1 + updates, updates=updates)
        variants: dict[str, FloatArray] = {"last": self.policy}
        save_policy = iteration in self.milestones
        if self.mu_sum is not None:
            self._record_averages(
                iteration, evaluation.edge_occupancy, row, variants, save_policy
            )
        if save_policy:
            self.checkpoints[iteration] = variants

        row.update(self.timer.end_diagnostic(tick, core_s))
        self.trace.append(row)

    def _record_averages(
        self,
        iteration: int,
        current_mu: FloatArray,
        row: dict[str, Any],
        variants: dict[str, FloatArray],
        save_policy: bool,
    ) -> None:
        # Step 0 averages represent the initial policy; later sums start at step 1.
        if iteration == 0:
            self.average_edge_occupancy = self.tail_edge_occupancy = current_mu
        else:
            halfway = iteration // 2
            assert self.mu_sum is not None
            self.average_edge_occupancy = self.mu_sum / iteration
            self.tail_edge_occupancy = (self.mu_sum - self.prefixes[halfway]) / (
                iteration - halfway
            )

        for key, mu in (
            ("avg", self.average_edge_occupancy),
            ("tail", self.tail_edge_occupancy),
        ):
            row[f"{key}_reward"] = float(self.model.r @ mu)
            c1, c2 = self.model.C @ mu
            row[f"{key}_cost1"] = float(c1)
            row[f"{key}_cost2"] = float(c2)
            if self.with_kl:
                row[f"{key}_trajectory_kl"] = trajectory_kl(self.model, mu)
            if save_policy:
                variants[key] = recover_policy(self.model, mu)

    def result(self, budget_multipliers: FloatArray) -> SolverResult:
        """Assemble the final SolverResult from the terminal trace and checkpoints."""
        final = self.trace[-1]
        policies = self.checkpoints[final["iteration"]]
        return SolverResult(
            policy=self.policy,
            edge_occupancy=self.evaluation.edge_occupancy,
            budget_multipliers=budget_multipliers,
            trace=self.trace,
            status="iteration_limit",
            diagnostics={"policy_evaluations": final["evaluations"]},
            checkpoints=self.checkpoints,
            average_edge_occupancy=self.average_edge_occupancy,
            average_policy=policies.get("avg"),
            tail_edge_occupancy=self.tail_edge_occupancy,
            tail_policy=policies.get("tail"),
        )
