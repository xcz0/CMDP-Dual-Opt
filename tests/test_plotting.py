"""Check the data underlying the figures without comparing pixels."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from icu_sepsis_cmdp.plotting.traces import ordered_trace, trace_grid


def test_trace_keeps_variants_and_checkpoint_order():
    frame = pd.DataFrame(
        {
            "problem": "LP",
            "group": "Policy space",
            "method": "NPG-PD",
            "variant": ["last", "avg", "last", "avg"],
            "iteration": [2, 2, 1, 1],
            "updates": [10, 10, 5, 5],
            "violation1": [-1, 3, 2, 4],
        }
    )
    with pytest.raises(ValueError, match="Duplicate checkpoint"):
        ordered_trace(pd.concat([frame, frame.iloc[:1]]))
    grid = trace_grid(ordered_trace(frame), {"violation1": "SOFA"})
    try:
        curves = {
            (tuple(line.get_xdata()), tuple(line.get_ydata()))
            for line in grid.axes[0, 0].lines
            if len(line.get_xdata())
        }
        assert curves == {((5, 10), (2, -1)), ((5, 10), (4, 3))}
    finally:
        plt.close(grid.figure)
