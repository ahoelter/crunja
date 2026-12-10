"""The description of a set of equations."""

from collections.abc import Callable
from typing import NamedTuple

import jax

from crunja.diff import Diff
from crunja.geometry import Grid
from crunja.settings import Material
from crunja.state import RHS, FieldSpec, Params, State

__all__ = ["EquationSet"]


class EquationSet(NamedTuple):
    """A set of equations: its fields, its parameters and its right-hand side.

    Attributes
    ----------
    fields : tuple of FieldSpec
        The fields that change in time: name, position in the grid cell and unit.
    make_params : Callable
        ``make_params(material, grid)``: the parameters the right-hand side reads,
        such as the background state, as arrays of type ``grid.dtype``. They are
        inputs of the right-hand side, so gradients can be taken with respect to
        them.
    make_rhs : Callable
        ``make_rhs(grid, diff)``: the right-hand side ``rhs(state, params, t)``,
        the time derivative of every field.
    max_signal_speed : Callable
        ``max_signal_speed(state, params)``: the largest speed at which a signal
        travels in ``state``, in m/s, as a 0-d array of the state's type (for
        flow, the largest ``|u| + c``). The CFL number of a run and the
        stability check before it use it.
    """

    fields: tuple[FieldSpec, ...]
    make_params: Callable[[Material, Grid], Params]
    make_rhs: Callable[[Grid, Diff], RHS]
    max_signal_speed: Callable[[State, Params], jax.Array]
