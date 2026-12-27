"""The edge layer that stencils and filters read their neighbour values from.

A stencil works on the points of one device, so far the whole grid. Beyond the first
and the last point along an axis it reads from an edge layer of ``width`` points on
each side. Who fills the layer is a ``parallelism`` block: on one device with a
periodic box, the layer holds the points from the opposite side; with several devices
it will hold the points of the neighbouring device. The stencil code is the same in
both cases.
"""

import operator
from collections.abc import Callable

import jax
import numpy as np

from crunja.geometry import Grid
from crunja.settings import AXES, SettingsError

__all__ = ["FillEdge", "as_index", "check_axis", "check_width"]

type FillEdge = Callable[[jax.Array, int, int], jax.Array]
"""Edge-layer filler ``(f, axis, width)`` -> ``f`` extended by ``width`` points on
both sides along ``axis``; made from a grid by a ``parallelism`` block."""


def as_index(value: object) -> int | None:
    """Return ``value`` as a Python integer, or None if it is no integer.

    NumPy integers count; ``bool`` and values that JAX knows only during the run do not.
    """
    if isinstance(value, bool | np.bool_):
        return None
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        return None


def check_axis(grid: Grid, f: jax.Array, axis: object) -> int:
    """Check the arguments ``(f, axis)`` of a stencil or filter and return the axis.

    Parameters
    ----------
    grid : Grid
        The grid of the field.
    f : jax.Array
        The field.
    axis : int
        The axis to act along: 0, 1 or 2 for ``x1``, ``x2``, ``x3``. A Python or
        NumPy integer, because it selects the code that is compiled; ``bool`` and
        values that JAX knows only during the run are refused (under ``jax.jit`` the
        axis must be a static argument).

    Returns
    -------
    int
        The axis as a Python integer.

    Raises
    ------
    ValueError
        If ``axis`` is not 0, 1 or 2, or ``f`` does not have three axes with
        ``grid.n[axis]`` points along ``axis``.
    """
    a = as_index(axis)
    if a not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, not {axis!r}")
    n = grid.n[a]
    if f.ndim != 3 or f.shape[a] != n:
        raise ValueError(
            f"the field must have three axes and n = {n} along {AXES[a]}, "
            f"as the grid; its shape is {f.shape}"
        )
    return a


def check_width(grid: Grid, width: int) -> None:
    """Check that every active axis of the grid has enough points for an edge layer.

    A stencil or filter that reads ``width`` neighbours on each side needs at
    least ``2 * width + 1`` points along every active axis, so that one stencil
    reads no point twice in a periodic box. Inactive axes (one grid point, see
    ``Grid.active``) are skipped: no stencil or filter acts along them. Stencils
    and filters call this when they are built, so a grid that is too small gives
    a clear error before the run.

    Parameters
    ----------
    grid : Grid
        The grid.
    width : int
        Number of neighbours on each side, >= 0.

    Raises
    ------
    SettingsError
        If an active axis has fewer than ``2 * width + 1`` points; the message
        names the first such axis, its number of points and the width.
    ValueError
        If ``width`` is not an integer >= 0.

    Notes
    -----
    This is the condition on the whole grid. A ``parallelism`` block that splits
    the grid across devices adds its own check on the parts when it is built.
    """
    w = as_index(width)
    if w is None or w < 0:
        raise ValueError(f"the edge-layer width must be an integer >= 0, not {width!r}")
    for name, n, active in zip(AXES, grid.n, grid.active, strict=True):
        # A stencil reads w neighbours on each side, 2w + 1 points in all; with fewer
        # points along the axis it would read some point twice in a periodic box.
        if active and n < 2 * w + 1:
            raise SettingsError(
                f"geometry.n: {n} points along {name} are too few for an edge "
                f"layer of width {w}; at least {2 * w + 1} are needed"
            )
