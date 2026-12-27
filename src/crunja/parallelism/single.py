"""Edge layer on one device in a box that is periodic in every direction.

The layer before the first point of an axis holds the last ``width`` points, and
the layer after the last point holds the first ``width`` points.
"""

import jax
import jax.numpy as jnp
from jax import lax

from crunja._checks import as_integer
from crunja.geometry import Grid
from crunja.parallelism.edge_layer import FillEdge
from crunja.registry import register

__all__ = ["make_fill_edge"]


@register("parallelism", "single")
def make_fill_edge(grid: Grid) -> FillEdge:
    """Make the periodic edge-layer filler of a grid on one device.

    Parameters
    ----------
    grid : Grid
        The grid; the box is periodic in every direction.

    Returns
    -------
    FillEdge
        ``fill_edge(f, axis, width)``: ``f`` extended by ``width`` points on both
        sides along ``axis``, with the same type. ``f`` must have ``grid.n[axis]``
        points along ``axis``; other axes may already carry an edge layer, so
        that filling two axes in turn also fills the corners.

    Raises
    ------
    ValueError
        From ``fill_edge``, if ``axis`` is not 0, 1 or 2, ``width`` is not an
        integer from 0 to ``grid.n[axis]``, or ``f`` does not have
        ``grid.n[axis]`` points along ``axis``.

    Notes
    -----
    ``fill_edge`` accepts any width up to ``grid.n[axis]``. Stencils and filters
    check the stricter limit of :func:`crunja.parallelism.check_width` when they
    are built. They do not fill along an inactive axis (one grid point, see
    ``Grid.active``), because they do not act along it.
    """

    def fill_edge(f: jax.Array, axis: int, width: int) -> jax.Array:
        a = as_integer(axis)
        if a not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, not {axis!r}")
        n = grid.n[a]
        w = as_integer(width)
        if w is None or not 0 <= w <= n:
            raise ValueError(
                f"the edge-layer width along axis {a} must be an integer "
                f"from 0 to {n}, not {width!r}"
            )
        if f.ndim != 3 or f.shape[a] != n:
            raise ValueError(
                f"the field must have {n} points along axis {a}, as the grid; "
                f"its shape is {f.shape}"
            )
        # Periodic layer: before the first point come the last w points, after the
        # last point the first w points:
        # [f_{n-w}, ..., f_{n-1} | f_0, ..., f_{n-1} | f_0, ..., f_{w-1}].
        before = lax.slice_in_dim(f, n - w, n, axis=a)
        after = lax.slice_in_dim(f, 0, w, axis=a)
        return jnp.concatenate((before, f, after), axis=a)

    return fill_edge
