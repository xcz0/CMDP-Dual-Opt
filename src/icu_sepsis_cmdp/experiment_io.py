"""Shared experiment configuration and serialization for reproducible results."""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from icu_sepsis_cmdp.env_loader import load_model
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import lp_exact


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--data-dir", type=Path, default=Path("data"))
    cli.add_argument("--out-dir", type=Path, default=Path("results"))
    cli.add_argument("--gamma", type=float, default=1.0)
    cli.add_argument("--tau-hard", type=float, default=0.01)
    cli.add_argument("--tau-sofa", type=float, default=10.0)
    cli.add_argument("--w-vp", type=float, default=1.0)
    cli.add_argument("--w-iv", type=float, default=0.5)
    return cli


def read_model(args):
    return load_model(
        args.data_dir,
        gamma=args.gamma,
        tau_hard=args.tau_hard,
        tau_sofa=args.tau_sofa,
        w_vp=args.w_vp,
        w_iv=args.w_iv,
    )


def config(args):
    return {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path, data):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=convert)
        + "\n",
        encoding="utf-8",
    )


def baseline_rows(model):
    uniform = 1 / np.bincount(model.states)[model.states]
    unconstrained = lp_exact.solve(model, budgets=None, verify_dual=False)
    if unconstrained.status != "optimal":
        raise RuntimeError(f"Unconstrained LP failed: {unconstrained.diagnostics}")
    baselines = [
        ("Raw expert", model.raw_metrics),
        ("Safe expert", evaluate(model, model.expert).returns),
        ("Safe uniform", evaluate(model, uniform).returns),
        ("Reward optimum", evaluate(model, unconstrained.policy).returns),
    ]
    return [
        dict(name=name, reward=j[0], cost1=j[1], cost2=j[2]) for name, j in baselines
    ]


def budget_point(model, budgets):
    """LP outcome shared by the audit and the Pareto grid."""
    result = lp_exact.solve(model, budgets, verify_dual=False)
    row = dict(d1=budgets[0], d2=budgets[1], status=result.status)
    if result.status == "optimal":
        assert result.budget_multipliers is not None
        row.update(
            reward=model.r @ result.edge_occupancy,
            lambda1=result.budget_multipliers[0],
            lambda2=result.budget_multipliers[1],
        )
    elif result.status != "infeasible":
        raise RuntimeError(result.diagnostics)
    return row
