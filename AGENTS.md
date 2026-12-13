# Repository Guidelines

## Project Structure

This project studies dual optimization for constrained Markov decision processes on tabular ICU-Sepsis data across two lines: two-budget clinical LP and three-budget trajectory-KL exponential cone programming (EXP).

- Read [the project status](docs/status.md) for current progress and key findings, [experiment results](docs/results.md) for consolidated tables, certificates, and figures, [the mathematical formulation](docs/theory/math_modeling.md) and [solver algorithms](docs/theory/algorithms.md) for derivations, [assumptions and defaults](docs/assumptions_and_defaults.md) for conventions and parameters, and [code architecture](docs/architecture.md) for module details and schemas.
- Keep reusable code in `src/icu_sepsis_cmdp/`. Use `core/` (`model.py`, `evaluation.py`, `kl.py`, `duals.py`) for CMDP models, Bellman evaluation, occupancy measures, trajectory KL, and fixed-price duals. Read official tables in `data/tables.py` and construct the model and ICU audit in `data/model.py`. Organize analyses by domain in `analysis/clinical.py`, `analysis/profiles.py`, `analysis/frontier.py`, and `analysis/stability.py`. Keep figure rendering in `plotting/`.
- Put optimization methods in `src/icu_sepsis_cmdp/solvers/`: shared `base.py`, `policy_runner.py`, and `trace.py`, clinical LP line under `solvers/lp/` (`exact.py`, `pd_pg.py`, `npg_pd.py`, `alm_npg.py`, `admm.py`, `regularized.py`), and trajectory-KL EXP line under `solvers/exp/` (`common.py`, `projection.py`, `certificates.py`, `cone_exact.py`, `radii.py`, `mirror.py`, `npg_pd.py`, `admm.py`).
- Store policies and their edge occupancies together as `PolicySolution` objects keyed by iterate variant. Use `SolverResult` for both LP and EXP, including conic certificate arrays. Keep scalar metrics in each `Checkpoint` variant under their trace column names. Certify prices once per checkpoint in `solvers/trace.py`.
- Keep reproducible experiment entry points and shared CLI/I/O helpers in `experiments/`: unified `python -m experiments` dispatcher (`__main__.py`, `common.py`) and subcommands (`audit.py`, `clinical.py`, `pareto.py`, `sensitivity.py`, `reference.py`, `trajectory.py`, `frontier.py`, `stability.py`).
- Keep synthetic-MDP unit tests in `tests/`.
- Place extracted official tables in the Git-ignored `data/` directory (`data/extras/` for auxiliary inputs such as `admissibleActions.txt`, `sofaScores.csv`, `stateClusterCenters.csv`), and experiment outputs in the Git-ignored `results/` directory.
