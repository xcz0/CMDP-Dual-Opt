"""Unified CLI entry point for the ICU-Sepsis experiments."""

from pathlib import Path

import typer

from . import (
    audit,
    clinical,
    exp_race,
    frontier,
    pareto,
    reference,
    sensitivity,
    stability,
    trajectory,
)
from .common import FiniteFloatOption, ModelOptions, NonNegativeFloatOption

app = typer.Typer(
    help=__doc__,
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.callback()
def model_options(
    ctx: typer.Context,
    data_dir: Path = Path("data"),
    gamma: FiniteFloatOption = 1.0,
    tau_hard: FiniteFloatOption = 0.01,
    tau_sofa: FiniteFloatOption = 10.0,
    w_vp: NonNegativeFloatOption = 1.0,
    w_iv: NonNegativeFloatOption = 0.5,
) -> None:
    """Set shared model options before the experiment name."""
    ctx.obj = ModelOptions(data_dir, gamma, tau_hard, tau_sofa, w_vp, w_iv)


app.command("audit")(audit.run)
app.command("clinical")(clinical.run)
app.command("pareto")(pareto.run)
app.command("sensitivity")(sensitivity.run)
app.command("reference")(reference.run)
app.command("trajectory")(trajectory.run)
app.command("frontier")(frontier.run)
app.command("stability")(stability.run)
app.command("exp-race")(exp_race.run)


if __name__ == "__main__":
    app()
