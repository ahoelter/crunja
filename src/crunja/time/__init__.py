"""Time steppers.

A ``time`` block advances the state by one time step. Built-in blocks:

- ``rk4``: the classical fourth-order Runge-Kutta scheme
  (:func:`crunja.time.rk4.rk4_step`).
"""

from crunja.time import rk4
from crunja.time.base import Stepper

__all__ = ["Stepper", "rk4"]
