"""Sets of equations.

An ``equations`` block is an :class:`EquationSet`: its fields, its parameters and its
right-hand side. Built-in sets:

- ``linear_acoustic_p_u``: the linear acoustic equations for pressure and velocity
  (:mod:`crunja.equations.linear_acoustic_p_u`).
"""

from crunja.equations import linear_acoustic_p_u
from crunja.equations.base import EquationSet

__all__ = ["EquationSet", "linear_acoustic_p_u"]
