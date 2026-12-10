"""Spatial filters that remove the grid-scale oscillations a central scheme leaves.

A ``filter`` block makes the filter of a grid. Built-in blocks:

- ``gaitonde_visbal_o2`` to ``gaitonde_visbal_o10``: the filters of Gaitonde and
  Visbal (2000) of order 2, 4, 6, 8 and 10 at ``alpha = 0``
  (:mod:`crunja.filter.explicit_central`).
"""

from crunja.filter import explicit_central
from crunja.filter.base import Filter
from crunja.filter.explicit_central import filter_coefficients

__all__ = ["Filter", "explicit_central", "filter_coefficients"]
