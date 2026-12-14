"""ADMM stopping and diagnostics for the two occupancy splittings."""

from math import isfinite

from .._types import FloatArray
from ..core import (
    FiniteKLSupport,
    Model,
    evaluate_normalized,
    recover_policy,
)
from ..core.kl import occupancy_kl
from .base import (
    Checkpoint,
    PolicySolution,
    RunTimer,
    SolverResult,
    iterate_metrics,
    validate_iterations,
)


class ADMMRun:
    """Stop on both splitting residuals. Evaluate recovered policies separately."""

    def __init__(
        self,
        model: Model,
        max_iter: int,
        log_every: int,
        rho: float,
        tol: float,
        alpha: float,
    ) -> None:
        validate_iterations(max_iter, log_every, rho=rho, tol=tol)
        if not 0 < alpha < 2:
            raise ValueError("alpha must lie in (0, 2)")
        self.timer = RunTimer()
        self.model = model
        self.max_iter = max_iter
        self.log_every = log_every
        self.tol = tol
        self.trace: list[Checkpoint] = []
        self.status = "iteration_limit"

    def record(
        self,
        k: int,
        rho: float,
        primal: float,
        dual: float,
        edge_mass: FloatArray,
        budget_dual: FloatArray,
        support: FiniteKLSupport | None = None,
    ) -> bool:
        """Log the first, periodic and terminal iterates. Return whether to stop."""
        if not isfinite(primal) or not isfinite(dual):
            raise ArithmeticError(f"nonfinite ADMM residual at iteration {k}")
        converged = primal <= self.tol and dual <= self.tol
        done = converged or k == self.max_iter
        if not done and k != 1 and k % self.log_every:
            return False

        tick, core_s = self.timer.begin_diagnostic()
        if converged:
            self.status = "converged"
        if support is not None:
            edge_mass = support.expand_occupancy(edge_mass)
        policy = recover_policy(self.model, edge_mass)
        evaluation = evaluate_normalized(self.model, policy)
        occupancy = evaluation.edge_occupancy
        kl = occupancy_kl(self.model, occupancy) if support is not None else None
        metrics = iterate_metrics(evaluation.returns, kl)
        metrics.update(rho=rho, primal_residual=primal, dual_residual=dual)
        self.trace.append(
            Checkpoint(
                iteration=k,
                updates=k,
                evaluations=len(self.trace) + 1,
                prices=rho * budget_dual,
                variants={"last": metrics},
                solutions={"last": PolicySolution(policy, occupancy)} if done else {},
                timing=self.timer.end_diagnostic(tick, core_s),
            )
        )
        return done

    def result(self, flow_dual: FloatArray, **diagnostics: float) -> SolverResult:
        last = self.trace[-1].variants["last"]
        return SolverResult.from_trace(
            self.status,
            self.trace,
            dict(
                primal_residual=last["primal_residual"],
                dual_residual=last["dual_residual"],
                policy_evaluations=len(self.trace),
                **diagnostics,
            ),
            flow_dual=flow_dual,
        )
