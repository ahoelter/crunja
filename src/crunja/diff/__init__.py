"""Spatial derivatives.

A ``diff`` block makes the derivative operator of a grid. Built-in blocks:

- ``explicit_central_o2``, ``explicit_central_o4``, ``explicit_central_o6``: explicit
  central differences of
  order 2, 4 and 6 (:mod:`crunja.diff.explicit_central`).
"""

from crunja.diff import explicit_central
from crunja.diff.base import Diff
from crunja.diff.explicit_central import central_coefficients

__all__ = ["Diff", "central_coefficients", "explicit_central"]
