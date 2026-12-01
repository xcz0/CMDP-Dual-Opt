"""Shared internal type aliases for icu_sepsis_cmdp."""

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]
type PathLike = str | Path

__all__ = ["ArrayLike", "BoolArray", "FloatArray", "IntArray", "PathLike"]
