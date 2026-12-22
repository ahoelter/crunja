"""Filling the edge layer that stencils and filters read their neighbours from.

A ``parallelism`` block makes the edge-layer filler of a grid. Built-in blocks:

- ``single``: one device, periodic in every direction
  (:func:`crunja.parallelism.single.make_fill_edge`).

So far this block also sets the boundary condition: the box is periodic because the
edge layer holds the points from the opposite side.
"""

from crunja.parallelism import single
from crunja.parallelism.edge_layer import FillEdge, check_axis, check_width

__all__ = ["FillEdge", "check_axis", "check_width", "single"]
