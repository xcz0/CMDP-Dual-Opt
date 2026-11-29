"""Solver configurations and conditional step-size comparisons for the benchmark."""

from types import ModuleType
from typing import Any

from icu_sepsis_cmdp.solvers import admm_lp, alm_npg, npg_pd, pd_pg


def admm_penalty_scan(model, budgets, limit):
    rows = []
    for alpha, rho in (
        (1.0, 4.0),
        (1.0, 0.25),
        (1.6, 4.0),
        (1.6, 0.25),
        (1.0, 2.0),
        (1.0, 0.5),
    ):
        result = admm_lp.solve(
            model,
            budgets,
            max_iter=limit,
            log_every=limit,
            alpha=alpha,
            rho=rho,
            tol=1e-9,
        )
        last = result.trace[-1]
        rows.append(
            dict(
                alpha=alpha,
                rho=rho,
                iterations=last["iteration"],
                status=result.status,
                **{
                    k: last[k]
                    for k in (
                        "primal_residual",
                        "dual_residual",
                        "violation1",
                        "violation2",
                    )
                },
            )
        )
    return rows


def benchmark_methods(args):
    methods: list[tuple[str, ModuleType, dict[str, Any]]] = [
        (
            "PD-PG",
            pd_pg,
            dict(max_iter=min(600, args.iterations), eta=1.0, dual_step=0.02),
        )
    ]
    milestones = sorted(
        {k for k in (600, 3000, args.iterations) if k <= args.iterations}
    )
    for normalize in (False, True):
        label = " normalized" if normalize else ""
        methods.append(
            (
                "NPG-PD" + label,
                npg_pd,
                dict(
                    max_iter=args.iterations,
                    eta=0.5,
                    dual_step=0.02,
                    normalize=normalize,
                    checkpoints=milestones,
                ),
            )
        )
        inner = args.inner_steps
        methods.append(
            (
                "ALM-NPG" + label,
                alm_npg,
                dict(
                    max_iter=(args.iterations + inner - 1) // inner,
                    eta=0.5,
                    rho=0.2,
                    inner_steps=inner,
                    normalize=normalize,
                    checkpoints=sorted({(k + inner - 1) // inner for k in milestones}),
                ),
            )
        )
    for label, rho, alpha, adaptive in (
        ("ADMM", 1.0, 1.0, False),
        ("ADMM relaxed", 1.0, 1.6, False),
        ("ADMM adaptive", 1.0, 1.6, True),
        ("ADMM rho=4", 4.0, 1.0, False),
    ):
        params = dict(
            max_iter=args.admm_iterations,
            rho=rho,
            tol=1e-9,
            alpha=alpha,
            adaptive=adaptive,
        )
        methods.append((label, admm_lp, params))
    return methods


def plateau_controls(name, solver, params, points):
    """Vary one step size only if the base run stalls above 0.1 percentage point."""
    if name not in ("NPG-PD normalized", "ALM-NPG normalized"):
        return []
    last = {
        row["updates"]: row
        for row in points
        if row["series"].method == name and row["series"].variant == "last"
    }
    if 3000 not in last or 5000 not in last:
        return []
    progress = abs(last[5000]["reward"] - last[3000]["reward"])
    if last[5000]["abs_reward_error"] <= 0.001 or progress >= 0.001:
        return []
    controls = []
    for key in ("eta", "dual_step" if solver is npg_pd else "rho"):
        for factor in (0.5, 2.0):
            controls.append(
                (
                    f"{name} {key} x{factor}",
                    solver,
                    {**params, key: params[key] * factor},
                )
            )
    return controls
