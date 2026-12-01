"""Benchmark CMDP solvers under clinical or trajectory-KL budgets."""

import argparse

from . import clinical_benchmark, trajectory_benchmark
from .cli import add_model_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="experiment", required=True)
    commands = {
        "clinical": clinical_benchmark,
        "trajectory": trajectory_benchmark,
    }
    parsers = {}
    for name, experiment in commands.items():
        cli = modes.add_parser(
            name, help=experiment.__doc__, description=experiment.__doc__
        )
        add_model_arguments(cli)
        experiment.add_arguments(cli)
        parsers[name] = cli
    args = parser.parse_args()
    commands[args.experiment].run(args, parsers[args.experiment])


if __name__ == "__main__":
    main()
