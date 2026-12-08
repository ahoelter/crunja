"""Uniform Cartesian grid of a periodic box.

The grid has ``n`` points per direction in the box ``[x0, x1)``. The spacing is
``dx = (x1 - x0) / n``: the end point ``x1`` is not a grid point, because in a
periodic box it is the same point as ``x0``. This follows CRUNA
(``geometry/grid_transform.f90``).
"""

import math
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from crunja.settings import Geometry

__all__ = ["Grid", "coordinates", "make_grid"]

_FLOAT_TYPES = (np.dtype(np.float32), np.dtype(np.float64))


@dataclass(frozen=True)
class Grid:
    """A uniform grid; hashable, so it can be a static argument of ``jax.jit``.

    Made with :func:`make_grid`, or directly as ``Grid(n, x0, x1, dtype)``; the
    entries are converted to tuples of Python numbers and checked, and ``dx`` is
    computed from them.

    Attributes
    ----------
    n : tuple of int
        Number of grid points in x, y and z, each >= 1.
    x0, x1 : tuple of float
        Lower and upper corner of the box in m, ``x1 > x0``; ``x1`` is not a grid
        point.
    dx : tuple of float
        Grid spacing in m, ``(x1 - x0) / n``.
    dtype : numpy.dtype
        Floating-point type of every array on this grid: ``float32``, or
        ``float64`` when JAX's 64-bit switch is on.

    Raises
    ------
    ValueError
        If an entry is invalid, or ``dtype`` is ``float64`` while JAX's 64-bit
        switch is off (JAX would then make ``float32`` arrays).
    """

    n: tuple[int, int, int]
    x0: tuple[float, float, float]
    x1: tuple[float, float, float]
    dtype: np.dtype[Any]
    dx: tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        """Normalise and check the entries, and compute ``dx``."""
        n = _int_triple(self.n, "n")
        x0 = _float_triple(self.x0, "x0")
        x1 = _float_triple(self.x1, "x1")
        if any(a >= b for a, b in zip(x0, x1, strict=True)):
            raise ValueError(f"grid x1 must be greater than x0: x0 = {x0}, x1 = {x1}")
        dtype = _float_type(self.dtype)
        dx = tuple((b - a) / m for a, b, m in zip(x0, x1, n, strict=True))
        for name, value in (("n", n), ("x0", x0), ("x1", x1), ("dtype", dtype)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "dx", (dx[0], dx[1], dx[2]))


def _float_type(dtype: DTypeLike) -> np.dtype[Any]:
    """Return ``dtype`` as ``float32`` or ``float64`` that JAX can make."""
    if dtype is None:  # np.dtype(None) would be float64
        raise ValueError("the grid type must be given: float32 or float64")
    result = np.dtype(dtype)
    if result not in _FLOAT_TYPES:
        raise ValueError(f"the grid type must be float32 or float64, not {result}")
    if result == np.float64 and not jax.config.jax_enable_x64:
        raise ValueError(
            "float64 needs JAX's 64-bit switch; call "
            "crunja.settings.apply_precision('double') before making the grid"
        )
    return result


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool | np.bool_) and isinstance(
        value, int | float | np.integer | np.floating
    )


def _items(value: Any) -> tuple[Any, ...]:
    try:
        return tuple(value)
    except TypeError:
        return ()


def _int_triple(value: Any, name: str) -> tuple[int, int, int]:
    """Return ``value`` as three Python integers >= 1."""
    items = _items(value)
    if len(items) != 3 or not all(
        isinstance(v, int | np.integer) and _is_number(v) and v >= 1 for v in items
    ):
        raise ValueError(f"grid {name} must be three integers >= 1, not {value!r}")
    return (int(items[0]), int(items[1]), int(items[2]))


def _float_triple(value: Any, name: str) -> tuple[float, float, float]:
    """Return ``value`` as three finite Python floats."""
    items = _items(value)
    if len(items) != 3 or not all(
        _is_number(v) and math.isfinite(float(v)) for v in items
    ):
        raise ValueError(f"grid {name} must be three finite numbers, not {value!r}")
    return (float(items[0]), float(items[1]), float(items[2]))


def make_grid(geometry: Geometry, dtype: DTypeLike) -> Grid:
    """Make the grid of a box.

    Parameters
    ----------
    geometry : Geometry
        Number of points and corners of the box, from the settings.
    dtype : numpy.dtype or str
        ``float32`` or ``float64``, usually from
        :func:`crunja.settings.apply_precision`.

    Returns
    -------
    Grid
        The grid, with ``dx = (x1 - x0) / n`` per direction.

    Raises
    ------
    ValueError
        If ``dtype`` is not ``float32`` or ``float64``, or is ``float64`` while
        JAX's 64-bit switch is off (JAX would then make ``float32`` arrays).
    """
    return Grid(geometry.n, geometry.x0, geometry.x1, _float_type(dtype))


def coordinates(grid: Grid) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the coordinates of the grid points in x, y and z.

    Parameters
    ----------
    grid : Grid
        The grid.

    Returns
    -------
    tuple of jax.Array
        Three 1-D arrays of type ``grid.dtype``: ``x0 + i * dx`` for
        ``i = 0, ..., n - 1`` in each direction. They are computed in double
        precision and rounded once to ``grid.dtype``.
    """
    x, y, z = (
        jnp.asarray(x0 + np.arange(n) * dx, dtype=grid.dtype)
        for n, x0, dx in zip(grid.n, grid.x0, grid.dx, strict=True)
    )
    return x, y, z
