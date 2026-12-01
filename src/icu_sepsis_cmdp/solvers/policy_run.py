"""Policy-space iteration, occupancy averaging and checkpoint recovery."""

from time import perf_counter

import numpy as np

from ..mdp_ops import evaluate, recover_policy, state_softmax, trajectory_kl
from .common import SolverResult, trace_row


class PolicyRun:
    """Record outer iterates and recover averaged policies at requested checkpoints."""

    def __init__(
        self,
        model,
        budgets,
        max_iter,
        log_every,
        checkpoints=(),
        *,
        average=False,
        with_kl=False,
    ):
        start = perf_counter()
        # LP mirror steps may explore zero-prior edges; finite path KL excludes them.
        self.logits = np.log(np.where(model.expert > 0, model.expert, 1e-12))
        self.with_kl = with_kl
        if with_kl:
            self.logits[model.expert == 0] = -np.inf
        self.policy = state_softmax(model, self.logits)
        self.evaluation = evaluate(model, self.policy, with_kl=with_kl)
        mu_sum = np.zeros_like(self.logits) if average else None
        self.model = model
        self.budgets = budgets
        self.start = start
        self.milestones = set(checkpoints) | {max_iter}
        if any(
            not isinstance(k, (int, np.integer)) or not 0 <= k <= max_iter
            for k in self.milestones
        ):
            raise ValueError(
                "checkpoint indices must be integers between zero and max_iter"
            )
        self.logged = set(range(0, max_iter + 1, log_every)) | self.milestones
        self.half_steps = {k // 2 for k in self.logged} if mu_sum is not None else set()
        self.prefixes = {}
        self.mu_sum = mu_sum
        self.average_edge_occupancy = None
        self.tail_edge_occupancy = None
        self.trace = []
        self.checkpoints = {}
        self.diagnostic_s = 0.0
        self.init_s = perf_counter() - start

        self.record(0, 0, np.zeros(len(budgets)))

    def advantage(self, budget_multipliers):
        evaluation = self.evaluation
        lagrangian_q = evaluation.reward_q - budget_multipliers @ evaluation.cost_q
        lagrangian_value = (
            evaluation.reward_value - budget_multipliers @ evaluation.cost_values
        )
        return lagrangian_q - lagrangian_value[self.model.states]

    def advance(self, logit_step):
        self.logits += logit_step
        self.policy = state_softmax(self.model, self.logits)
        self.evaluation = evaluate(self.model, self.policy, with_kl=self.with_kl)

    def record(self, iteration, updates, prices):
        evaluation = self.evaluation
        if self.mu_sum is not None:
            if iteration > 0:
                self.mu_sum += evaluation.edge_occupancy
            if iteration in self.half_steps:
                self.prefixes[iteration] = self.mu_sum.copy()
        if iteration not in self.logged:
            return

        tick = perf_counter()
        row = trace_row(iteration, self.start, evaluation.returns, prices, self.budgets)
        if self.with_kl:
            row["trajectory_kl"] = trajectory_kl(self.model, evaluation.edge_occupancy)
            row["violation_kl"] = row["trajectory_kl"] - self.budgets[2]
        row.update(evaluations=1 + updates, updates=updates)
        variants = {"last": self.policy}
        save_policy = iteration in self.milestones
        if self.mu_sum is not None:
            self._record_averages(
                iteration, evaluation.edge_occupancy, row, variants, save_policy
            )
        if save_policy:
            self.checkpoints[iteration] = variants

        row["core_s"] = tick - self.start - self.diagnostic_s - self.init_s
        self.diagnostic_s += perf_counter() - tick
        row.update(
            init_s=self.init_s,
            diagnostic_s=self.diagnostic_s,
            elapsed=perf_counter() - self.start,
        )
        self.trace.append(row)

    def _record_averages(self, iteration, current_mu, row, variants, save_policy):
        # At step zero both averages represent the initial policy. Later sums start at step one.
        if iteration == 0:
            self.average_edge_occupancy = self.tail_edge_occupancy = current_mu
        else:
            halfway = iteration // 2
            self.average_edge_occupancy = self.mu_sum / iteration
            self.tail_edge_occupancy = (self.mu_sum - self.prefixes[halfway]) / (
                iteration - halfway
            )

        for key, mu in (
            ("avg", self.average_edge_occupancy),
            ("tail", self.tail_edge_occupancy),
        ):
            row[f"{key}_reward"] = self.model.r @ mu
            row[f"{key}_cost1"], row[f"{key}_cost2"] = self.model.C @ mu
            if self.with_kl:
                row[f"{key}_trajectory_kl"] = trajectory_kl(self.model, mu)
            if save_policy:
                variants[key] = recover_policy(self.model, mu)

    def result(self, budget_multipliers) -> SolverResult:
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
