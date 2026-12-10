"""Spatial filters that remove the grid-scale oscillations a central scheme leaves.

A ``filter`` block makes the filter of a grid. Built-in blocks:

- ``explicit_central_o2`` to ``explicit_central_o10``: the explicit Padé-type central
  filters of Gaitonde and Visbal (2000) of order 2, 4, 6, 8 and 10, at ``alpha = 0``
  (:mod:`crunja.filter.pade_central`).
"""

from crunja.filter import pade_central
from crunja.filter.base import Filter
from crunja.filter.pade_central import filter_coefficients

__all__ = ["Filter", "filter_coefficients", "pade_central"]
