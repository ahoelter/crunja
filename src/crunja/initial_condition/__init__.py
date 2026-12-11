"""Initial conditions.

An ``initial_condition`` block makes the state at the start of a run. Built-in
blocks:

- ``gauss_pulse``: a Gaussian pressure pulse with zero velocity
  (:func:`crunja.initial_condition.gauss_pulse.gauss_pulse`).
"""

from crunja.initial_condition import gauss_pulse
from crunja.initial_condition.base import InitialCondition

__all__ = ["InitialCondition", "gauss_pulse"]
