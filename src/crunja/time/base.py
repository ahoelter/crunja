"""The type of a time stepper."""

from collections.abc import Callable

import jax

from crunja.state import RHS, Params, State

__all__ = ["Stepper"]

type Stepper = Callable[[RHS, State, Params, jax.Array, float], State]
"""Time stepper ``(rhs, state, params, t, dt)`` -> the state at ``t + dt``.

``t`` is a 0-d array of the state's type and ``dt`` a Python ``float``, so that a
float32 state stays float32. A stepper may carry the attribute
``imaginary_stability_limit``, the largest ``|λ| dt`` for eigenvalues ``λ`` of the
right-hand side on the imaginary axis; the CFL check before a run reads it and only
reports the CFL number if it is missing. It may also carry ``rhs_evaluations``, the
number of evaluations of the right-hand side in one step, an integer >= 1; the progress
lines of a run then show the time per evaluation."""
