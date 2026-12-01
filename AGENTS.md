# Repository Guidelines

## Project Structure

This project studies dual optimization for constrained Markov decision processes on tabular ICU-Sepsis data across two lines: two-budget clinical LP and three-budget trajectory-KL exponential cone programming (EXP).

- Read [the project status](docs/status.md) for current progress and key findings, [the mathematical formulation](docs/theory/math_modeling.md) and [solver algorithms](docs/theory/algorithms.md) for derivations, [assumptions and defaults](docs/assumptions_and_defaults.md) for conventions and parameters, and [code architecture](docs/architecture.md) for module details and schemas.
- Keep reusable code in `src/icu_sepsis_cmdp/`. Use `core/` (`model.py`, `evaluation.py`, `kl.py`, `duals.py`) for CMDP models, exact Bellman evaluation, occupancy measures, trajectory KL, and fixed-price duals; `env_loader.py` for data validation and safe-edge construction; and `plotting/` (`style.py`, `clinical.py`, `trajectory.py`) for figure rendering.
- Put optimization methods in `src/icu_sepsis_cmdp/solvers/`: shared `base.py` and `policy_runner.py`, clinical LP line under `solvers/lp/` (`exact.py`, `pd_pg.py`, `npg_pd.py`, `alm_npg.py`, `admm.py`), and trajectory-KL EXP line under `solvers/exp/` (`common.py`, `projection.py`, `certificates.py`, `cone_exact.py`, `npg_pd.py`, `admm.py`).
- Keep reproducible experiment entry points and shared experiment helpers in `experiments/` (`data_audit.py`, `benchmark.py` dispatching `clinical` and `trajectory`, `exp_reference.py`, `kl_frontier.py`, `pareto_scan.py`, `sensitivity.py`).
- Keep synthetic-MDP unit tests in `tests/`.
- Place extracted official tables in the Git-ignored `data/` directory (`data/extras/` for auxiliary inputs such as `admissibleActions.txt`, `sofaScores.csv`, `stateClusterCenters.csv`), and experiment outputs in the Git-ignored `results/` directory.
