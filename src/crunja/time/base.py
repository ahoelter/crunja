"""The type of a time stepper."""

from collections.abc import Callable

import jax

from crunja.state import RHS, Params, State

__all__ = ["Stepper"]

type Stepper = Callable[[RHS, State, Params, jax.Array, float], State]
"""Time stepper ``(rhs, state, params, t, dt)`` -> the state at ``t + dt``."""
