"""Translate solver checkpoints into the shared LP and trajectory-KL trace format."""

import numpy as np

from .files import read_csv, write_csv

FEAS_TOL = 1e-8
METRICS = ("reward", "cost1", "cost2")
TRACE_COLUMNS = (
    "problem",
    "method",
    "variant",
    "iteration",
    "updates",
    "evaluations",
    "reward",
    "reward_error",
    "cost1",
    "cost2",
    "trajectory_kl",
    "violation1",
    "violation2",
    "violation_kl",
    "feasible",
    "lambda1",
    "lambda2",
    "tau",
    "dual_lambda1",
    "dual_lambda2",
    "dual_tau",
    "dual_value",
    "duality_gap",
    "dual_suboptimality",
    "bellman_residual",
    "rho",
    "primal_residual",
    "dual_residual",
    "elapsed_s",
    "init_s",
    "core_s",
    "diagnostic_s",
)


def checkpoint_rows(record, problem, method, limits, optimum, upper, residual):
    """Expand one checkpoint using the same dual bound for all policy variants."""
    common = {
        key: record[key]
        for key in (
            "iteration",
            "updates",
            "evaluations",
            "init_s",
            "core_s",
            "diagnostic_s",
            "lambda1",
            "lambda2",
            "rho",
            "primal_residual",
            "dual_residual",
        )
        if key in record
    }
    common.update(
        problem=problem,
        method=method,
        elapsed_s=record["elapsed"],
        dual_lambda1=max(record["lambda1"], 0.0),
        dual_lambda2=max(record["lambda2"], 0.0),
        dual_value=upper,
        dual_suboptimality=upper - optimum,
        bellman_residual=residual,
    )
    if problem == "EXP":
        common.update(tau=record["tau"], dual_tau=max(record["tau"], 0.0))
    for variant, prefix in (("last", ""), ("avg", "avg_"), ("tail", "tail_")):
        if prefix + "reward" not in record:
            continue
        reward, cost1, cost2 = (record[prefix + field] for field in METRICS)
        costs = [cost1, cost2]
        row = dict(
            common,
            variant=variant,
            reward=reward,
            reward_error=reward - optimum,
            duality_gap=upper - reward,
            cost1=cost1,
            cost2=cost2,
            violation1=cost1 - limits[0],
            violation2=cost2 - limits[1],
        )
        if problem == "EXP":
            kl = record[prefix + "trajectory_kl"]
            costs.append(kl)
            row.update(trajectory_kl=kl, violation_kl=kl - limits[2])
        row["feasible"] = bool(np.all(np.subtract(costs, limits) <= FEAS_TOL))
        yield row


def write_trace(path, rows):
    write_csv(path, rows, columns=TRACE_COLUMNS)


def read_clinical_trace(path):
    """Decode the combined method and averaging label used by older clinical runs."""
    rows = read_csv(path)
    for row in rows:
        if "algorithm" in row:
            label = row.pop("algorithm")
            variant = "last"
            for suffix, key in ((" mean", "avg"), (" tail", "tail")):
                if label.endswith(suffix):
                    label, variant = label.removesuffix(suffix), key
                    break
            row.update(problem="LP", method=label, variant=variant)
    return rows
