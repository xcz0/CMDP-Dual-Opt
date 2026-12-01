"""Shared experiment CLI options and run metadata for reproducible results."""

import argparse
import platform
from pathlib import Path

import numpy as np
import scipy

from icu_sepsis_cmdp.env_loader import load_model


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    add_model_arguments(cli)
    return cli


def add_model_arguments(cli):
    cli.add_argument("--data-dir", type=Path, default=Path("data"))
    cli.add_argument("--out-dir", type=Path, default=Path("results"))
    cli.add_argument("--gamma", type=float, default=1.0)
    cli.add_argument("--tau-hard", type=float, default=0.01)
    cli.add_argument("--tau-sofa", type=float, default=10.0)
    cli.add_argument("--w-vp", type=float, default=1.0)
    cli.add_argument("--w-iv", type=float, default=0.5)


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
