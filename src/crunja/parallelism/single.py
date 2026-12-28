"""Edge layer on one device in a box that is periodic in every direction.

The layer before the first point of an axis holds the last ``width`` points, and
the layer after the last point holds the first ``width`` points.
"""

import jax
import jax.numpy as jnp
from jax import lax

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
        From ``fill_edge``, if ``width`` is larger than ``grid.n[axis]``, or ``f`` does
        not have ``grid.n[axis]`` points along ``axis``.

    Notes
    -----
    ``fill_edge`` accepts any width up to ``grid.n[axis]``. Stencils and filters
    check the stricter limit of :func:`crunja.parallelism.check_width` when they
    are built. They do not fill along an inactive axis (one grid point, see
    ``Grid.active``), because they do not act along it.
    """

    def fill_edge(f: jax.Array, axis: int, width: int) -> jax.Array:
        n = grid.n[axis]
        # In both cases the slices below would silently read other points.
        if width > n:
            raise ValueError(f"the edge layer is wider than the axis: {width} > {n}")
        if f.shape[axis] != n:
            raise ValueError(
                f"the field has {f.shape[axis]} points along axis {axis}, the grid {n}"
            )
        # Periodic layer: before the first point come the last w = width points,
        # after the last point the first w points:
        # [f_{n-w}, ..., f_{n-1} | f_0, ..., f_{n-1} | f_0, ..., f_{w-1}].
        before = lax.slice_in_dim(f, n - width, n, axis=axis)
        after = lax.slice_in_dim(f, 0, width, axis=axis)
        return jnp.concatenate((before, f, after), axis=axis)

    return fill_edge
