# Repository Guidelines

## Project Structure

This project studies dual optimization for constrained Markov decision processes using ICU-Sepsis data. Read [the project plan](docs/plan.md) for the objective, risk budgets, and solver definitions.

- Keep reusable code in `src/icu_sepsis_cmdp/`. Use `env_loader.py` for data loading and admissible actions, `mdp_ops.py` for policy evaluation and occupancy measures, and `plotting.py` for figures.
- Put each optimization method in `solvers/` within the package. The plan designates `lp_exact.py` as the SciPy HiGHS reference solver.
- Use `experiments/` for the data audit, solver benchmarks, and Pareto scans. These scripts currently contain only module docstrings.
- Place extracted tables in the Git-ignored `data/` directory. Auxiliary inputs such as `admissibleActions.txt` belong in `data/extras/`.
