"""Containers for the fields that change in time.

The state is a dict from field name to an array of shape ``grid.n``. JAX functions
take such a dict of arrays as one argument (JAX calls it a pytree), and
``jax.tree.map`` applies a function to each array in it. Fields are accessed by name:
JAX returns dicts from its transformations with the keys sorted, so the order of the
keys carries no meaning. Each set of equations describes its fields with a table of
:class:`FieldSpec`.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from crunja.geometry import Grid

__all__ = ["FieldSpec", "Params", "RHS", "State", "zeros_state"]

type State = dict[str, jax.Array]
"""The fields that change in time, by name, each of shape ``grid.n``."""

type Params = dict[str, jax.Array]
"""Arrays the equations take as input, such as material fields; differentiable. They
are inputs of the compiled step, not constants of it, so their values can change
without compiling it again."""

type RHS = Callable[[State, Params, jax.Array], State]
"""Right-hand side ``(state, params, t)`` -> time derivative of every field."""


@dataclass(frozen=True)
class FieldSpec:
    """Description of one field of a set of equations.

    Attributes
    ----------
    name : str
        Name of the field, such as ``pressure`` or ``velocity_1``.
    position : tuple of float
        Where the field lives in the grid cell, in grid spacings from the grid
        point, each in ``[0, 1)``; ``(0, 0, 0)`` on a collocated grid. Staggered
        grids put some fields at ``0.5``.
    unit : str
        SI unit of the field, such as ``Pa`` or ``m/s``, in LaTeX math notation
        without ``$``, such as ``kg/m^3``.
    symbol : str, optional
        Symbol of the field in LaTeX math notation without ``$``, such as ``p'`` or
        ``u_1``, for the labels of plots; empty by default, and a plot then shows the
        name.
    """

    name: str
    position: tuple[float, float, float]
    unit: str
    symbol: str = ""

    def __post_init__(self) -> None:
        """Check the entries and store the position as a tuple of floats."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"a field name must be a non-empty string: {self!r}")
        if not isinstance(self.unit, str) or "$" in self.unit:
            raise ValueError(f"a field unit must be a string without $: {self!r}")
        if not isinstance(self.symbol, str) or "$" in self.symbol:
            raise ValueError(f"a field symbol must be a string without $: {self!r}")
        try:
            position = tuple(float(p) for p in self.position)
        except (TypeError, ValueError):
            position = ()
        if len(position) != 3 or not all(0 <= p < 1 for p in position):
            raise ValueError(
                f"a field position must be three numbers in [0, 1): {self!r}"
            )
        object.__setattr__(self, "position", position)


def zeros_state(grid: Grid, fields: Sequence[FieldSpec]) -> State:
    """Make a state with every field zero.

    Parameters
    ----------
    grid : Grid
        The grid; it sets shape and type of the arrays.
    fields : sequence of FieldSpec
        The fields.

    Returns
    -------
    State
        One zero array of shape ``grid.n`` and type ``grid.dtype`` per field.

    Raises
    ------
    ValueError
        If two fields have the same name.
    """
    names = [field.name for field in fields]
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        raise ValueError(f"fields listed more than once: {', '.join(repeated)}")
    return {name: jnp.zeros(grid.n, dtype=grid.dtype) for name in names}
