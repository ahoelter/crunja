"""The type of an initial condition."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from crunja.geometry import Grid
from crunja.state import FieldSpec, State

__all__ = ["InitialCondition"]

type InitialCondition = Callable[[Grid, Sequence[FieldSpec], Mapping[str, Any]], State]
"""Initial condition ``(grid, fields, options)`` -> the state at the start of a run,
one array of type ``grid.dtype`` per field; ``options`` are the entries of the
``[initial_condition]`` section other than ``name``."""
