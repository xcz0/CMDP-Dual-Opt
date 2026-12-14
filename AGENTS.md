# Repository Guidelines

This project studies dual optimization on tabular ICU-Sepsis data with a two-budget clinical LP and a three-budget trajectory-KL exponential cone program (EXP).

## Documentation

- Start with the [research overview](README.md). Keep evidence in [experiment results](docs/results.md), definitions and proofs in [mathematical modeling](docs/theory/math_modeling.md), and solver derivations in [algorithms](docs/theory/algorithms.md).
- Maintain [conventions and defaults](docs/assumptions_and_defaults.md), [architecture and schemas](docs/architecture.md), and [reproduction instructions](docs/reproduction.md) alongside the relevant changes. Keep [research topics](docs/future_work/README.md) limited to open questions.

## Implementation

- Keep reusable code in `src/icu_sepsis_cmdp/`. Use `core/` for models, Bellman evaluation, occupancies, trajectory KL and fixed-price duals. Read official tables in `data/tables.py`, build the safe model in `data/model.py` and check absorption for every configuration. Request `with_audit=True` for the raw clinician baseline and action-grid report.
- Keep domain analyses in `analysis/` and rendering in `plotting/`. Under `solvers/`, share results, timing and validation in `base.py`, policy operations and occupancy averaging in `policy_runner.py`, ADMM stopping and recovery in `admm_runner.py`, and price certification in `trace.py`.
- Keep family updates in the respective LP and EXP `policy.py` and `admm.py` modules. Cache LP Cholesky and reduced EXP LU factors once per run. Use batched `exp/projection.py`, `lp/regularized.py` for regularized controls and `exp/dual_second_order.py` for second-order dual solvers.
- Use SciPy HiGHS dual simplex in `lp/exact.py`. Share `solve_occupancy_lp`, `occupancy_variables` and `occupancy_residuals` with the saturation solver. Identify the LP optimal face by complementarity and check its intersection with finite KL support using the independent support LP and relative-interior witnesses. Keep the independent dual LP and conditional action caps.
- Use explicit CVXPY/Clarabel constraints in `exp/common.py` and check KKT conditions on full and reduced supports in `exp/certificates.py`. Propagate solver exceptions and distinguish infeasibility from numerical uncertainty.
- Pair policies and edge occupancies in `PolicySolution` by variant. Return `SolverResult` for both families, including conic certificate arrays. Store scalar metrics in each `Checkpoint` variant under trace column names. Certify prices once per checkpoint.

## Experiments and validation

- Keep the Typer dispatcher, shared CLI/I/O helpers and subcommands in `experiments/`. Place model options before the subcommand and experiment flags after it. Use Pandas tables and Seaborn/Matplotlib. Redraw current artifacts with `--plot-only`.
- Keep official tables in ignored `data/` with auxiliary inputs in `data/extras/`, generated outputs in ignored `results/`, and report snapshots in `docs/figures/`.
- Use pytest and Hypothesis in `tests/`. Prefer analytic instances, mathematical properties and numerical regressions. Use synthetic tables for CLI and redraw tests. Avoid dependencies on host processes, historical schemas, column order and plot pixels.
- Run `uv run ruff check src experiments tests`, `uv run ruff format --check src experiments tests` and `OPENBLAS_NUM_THREADS=1 HYPOTHESIS_PROFILE=ci uv run python -m pytest -q`. See [tests](tests/README.md) for separate core and smoke commands.
- Follow the [cross-version procedure](docs/reproduction.md#跨版本复核). Use identical inputs and solver settings in separate output directories. Compare returns, costs, KL, feasibility, certificates, radii and traces in original units. Report timing separately.
