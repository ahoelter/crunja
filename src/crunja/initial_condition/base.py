"""The type of an initial condition."""

from collections.abc import Callable, Mapping
from typing import Any

from crunja.equations import EquationSet
from crunja.geometry import Grid
from crunja.state import Params, State

__all__ = ["InitialCondition"]

type InitialCondition = Callable[[Grid, EquationSet, Params, Mapping[str, Any]], State]
"""Initial condition ``(grid, equations, params, options)`` -> the state at the start
of a run, one array of type ``grid.dtype`` per field of ``equations``. ``params`` is
the background state of the equations, ``options`` the entries of the
``[initial_condition]`` section other than ``name``, read with ``options[key]`` or
``options.get(key, default)``, which also stores the value with the run. The initial
condition describes the physics (for example a pressure pulse); the equation set says
which fields hold it."""
