"""Profile LP mixing states and compare safety thresholds and exposure weights."""

from argparse import Namespace

import numpy as np

from icu_sepsis_cmdp.core import (
    OCCUPANCY_THRESHOLD,
    action_levels,
    active_action_counts,
    evaluate,
)
from icu_sepsis_cmdp.env_loader import clinical_features
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact

if __package__:
    from .cli import config, parser, read_model
    from .files import write_csv, write_json
else:  # Direct script execution.
    from cli import config, parser, read_model
    from files import write_csv, write_json


FEATURE_SOURCE = (
    "https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/"
    "icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L17-L35"
)


def profile(model, result, data_dir):
    sofa, mean_bp, lactate = clinical_features(data_dir, model.n)
    ev = evaluate(model, result.policy)
    active = result.edge_occupancy > OCCUPANCY_THRESHOLD
    counts = active_action_counts(model, result.edge_occupancy)
    rows = []
    for edge in np.flatnonzero(active & (counts[model.states] > 1)):
        s, a = model.states[edge], model.actions[edge]
        iv, vp = action_levels(a)
        qr = ev.reward_q[edge]
        q1, q2 = ev.cost_q[:, edge]
        rows.append(
            dict(
                state=s,
                sofa=sofa[s],
                mean_bp_z=mean_bp[s],
                arterial_lactate_z=lactate[s],
                action=a,
                iv=iv,
                vp=vp,
                lp_prob=result.policy[edge],
                expert_prob=model.expert[edge],
                q_reward=qr,
                q_sofa=q1,
                q_dose=q2,
                q_adjusted=qr - result.budget_multipliers @ [q1, q2],
            )
        )
    return rows


def sensitivity_row(model, doctor, budgets, result, scan, mode):
    row = dict(
        scan=scan,
        budget_mode=mode,
        tau_hard=model.audit["tau_hard"],
        w_vp=model.audit["w_vp"],
        w_iv=model.audit["w_iv"],
        safe_pairs=len(model.r),
        doctor_reward=doctor[0],
        doctor_cost1=doctor[1],
        doctor_cost2=doctor[2],
        d1=budgets[0],
        d2=budgets[1],
        status=result.status,
    )
    if result.status == "optimal":
        j, c1, c2 = evaluate(model, result.policy).returns
        if max(c1 - budgets[0], c2 - budgets[1]) > 1e-8:
            raise ValueError("LP policy violates a sensitivity budget")
        row.update(reward=j, cost1=c1, cost2=c2, gain_pp=100 * (j - doctor[0]))
    elif result.status != "infeasible":
        raise RuntimeError(result.diagnostics)
    return row


def main():
    cli = parser(__doc__)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    args = cli.parse_args()
    model = read_model(args)
    doctor = evaluate(model, model.expert).returns
    main_budget = args.budget_factor * doctor[1:]
    ref = lp_exact.solve(model, main_budget)
    if ref.status != "optimal":
        raise RuntimeError(f"Cannot profile the reference policy: {ref.status}")
    write_csv(args.out_dir / "state_profiles.csv", profile(model, ref, args.data_dir))
    rows = []
    last_fixed = np.inf
    for tau in sorted({0.01, 0.02, 0.05, 0.10, args.tau_hard}):
        scenario = Namespace(**{**vars(args), "tau_hard": tau})
        m = model if tau == args.tau_hard else read_model(scenario)
        expert = evaluate(m, m.expert).returns
        solved = {}
        for mode, budgets in (
            ("fixed", main_budget),
            ("relative", args.budget_factor * expert[1:]),
        ):
            key = tuple(budgets)
            if key not in solved:
                solved[key] = (
                    ref if m is model else lp_exact.solve(m, budgets, verify_dual=False)
                )
            row = sensitivity_row(m, expert, budgets, solved[key], "threshold", mode)
            rows.append(row)
            if mode == "fixed":
                value = row.get("reward", -np.inf)
                if value > last_fixed + 1e-8:
                    raise ValueError(
                        "Tightening safe support increased fixed-budget reward"
                    )
                last_fixed = value
    for vp, iv in sorted({(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (args.w_vp, args.w_iv)}):
        scenario = Namespace(**{**vars(args), "w_vp": vp, "w_iv": iv})
        m = model if (vp, iv) == (args.w_vp, args.w_iv) else read_model(scenario)
        expert = evaluate(m, m.expert).returns
        budgets = args.budget_factor * expert[1:]
        result = ref if m is model else lp_exact.solve(m, budgets, verify_dual=False)
        rows.append(sensitivity_row(m, expert, budgets, result, "weight", "relative"))
    write_csv(args.out_dir / "sensitivity.csv", rows)
    write_json(
        args.out_dir / "sensitivity_config.json",
        dict(
            config=config(args),
            feature_source=FEATURE_SOURCE,
            feature_columns_zero_based=dict(mean_bp=9, lactate=30),
        ),
    )


if __name__ == "__main__":
    main()
