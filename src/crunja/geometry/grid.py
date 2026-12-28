"""Uniform Cartesian grid of a periodic box.

The grid has ``n`` points per direction in the box ``[x_min, x_max)``. The
spacing is ``dx = (x_max - x_min) / n``: the end point ``x_max`` is not a grid
point, because in a periodic box it is the same point as ``x_min``. This follows
CRUNA (``geometry/grid_transform.f90``). The directions are ``x1``, ``x2`` and
``x3``, the array axes 0, 1 and 2.
"""

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from crunja.settings import AXES, Geometry

__all__ = ["Grid", "coordinates", "make_grid"]


@dataclass(frozen=True)
class Grid:
    """A uniform grid; it cannot be changed.

    It holds no arrays, only numbers and the float type, so it is hashable: JAX can
    take it as a static argument of ``jax.jit``, a value that is a constant of the
    compiled function.

    Made with :func:`make_grid` from the settings, which have checked the entries. Made
    directly, as ``Grid(n, x_min, x_max, dtype)``, it takes them as they are: tuples of
    Python numbers and a ``numpy.dtype``; only the errors below are found. ``dx`` is
    computed from them.

    Attributes
    ----------
    n : tuple of int
        Number of grid points along ``x1``, ``x2`` and ``x3``, each >= 1.
    x_min, x_max : tuple of float
        Lower and upper corner of the box in m, ``x_max > x_min``; ``x_max`` is
        not a grid point.
    dx : tuple of float
        Grid spacing in m, ``(x_max - x_min) / n``.
    dtype : numpy.dtype
        Floating-point type of every array on this grid: ``float32``, or
        ``float64`` when JAX's 64-bit switch is on.
    active : tuple of bool
        Whether each axis is active, that is, has more than one grid point. An
        axis with one point is inactive: no derivative, filter or edge layer acts
        along it, so ``n3 = 1`` gives a 2D run. Its ``dx`` is the box length and
        is not a spacing between grid points. Derived from ``n``.

    Raises
    ------
    ValueError
        If ``x_max`` is not greater than ``x_min``, or ``dtype`` is ``float64`` while
        JAX's 64-bit switch is off (JAX would then make ``float32`` arrays).
    """

    n: tuple[int, int, int]
    x_min: tuple[float, float, float]
    x_max: tuple[float, float, float]
    dtype: np.dtype[Any]
    dx: tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        """Check the corners and the float type, and compute ``dx``."""
        for axis, a, b in zip(AXES, self.x_min, self.x_max, strict=True):
            # Without this, equal or swapped corners would give a wrong dx unnoticed.
            if not a < b:  # also refuses NaN
                raise ValueError(
                    f"grid x_max must be greater than x_min in {axis}: {b!r} <= {a!r}"
                )
        if self.dtype == np.float64 and not jax.config.jax_enable_x64:
            raise ValueError(
                "float64 needs JAX's 64-bit switch; call "
                "crunja.settings.apply_precision('double') before making the grid"
            )
        # Periodic box: dx = (x_max - x_min) / n, so x_max is not a grid point; it
        # is the same point as x_min.
        dx = tuple(
            (b - a) / m for a, b, m in zip(self.x_min, self.x_max, self.n, strict=True)
        )
        # The dataclass is frozen; this is how it sets its own entries.
        object.__setattr__(self, "dx", dx)

    @property
    def active(self) -> tuple[bool, bool, bool]:
        """Whether each axis has more than one grid point; see the class."""
        return (self.n[0] > 1, self.n[1] > 1, self.n[2] > 1)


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
        The grid, with ``dx = (x_max - x_min) / n`` per direction.

    Raises
    ------
    ValueError
        If ``dtype`` is ``float64`` while JAX's 64-bit switch is off (JAX would then
        make ``float32`` arrays).
    """
    return Grid(geometry.n, geometry.x_min, geometry.x_max, np.dtype(dtype))


def coordinates(grid: Grid) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the coordinates of the grid points along ``x1``, ``x2`` and ``x3``.

    Parameters
    ----------
    grid : Grid
        The grid.

    Returns
    -------
    tuple of jax.Array
        Three 1-D arrays of type ``grid.dtype``: ``x_min + i * dx`` for
        ``i = 0, ..., n - 1`` in each direction. They are computed in double
        precision and rounded once to ``grid.dtype``.
    """
    # x_i = x_min + i · dx in double precision (NumPy), then rounded once to the
    # grid type, so a float32 grid has no accumulated rounding error.
    x1, x2, x3 = (
        jnp.asarray(x_min + np.arange(n) * dx, dtype=grid.dtype)
        for n, x_min, dx in zip(grid.n, grid.x_min, grid.dx, strict=True)
    )
    return x1, x2, x3
