"""Classical fourth-order Runge-Kutta scheme.

One step from ``t`` to ``t + dt`` of ``dq/dt = rhs(q, t)``:

    k1 = rhs(q,               t)
    k2 = rhs(q + dt/2 · k1,   t + dt/2)
    k3 = rhs(q + dt/2 · k2,   t + dt/2)
    k4 = rhs(q + dt · k3,     t + dt)
    q(t + dt) = q + dt/6 · (k1 + 2 k2 + 2 k3 + k4)

as CRUNA's ``time/rk_o4_e.f90``, evaluated in the same order. The scheme is of
fourth order in time and stable for eigenvalues ``λ`` of the right-hand side on the
imaginary axis up to ``|λ| dt = 2√2``, the limit used by the CFL check before a run.
"""

import math

import jax

from crunja.registry import register
from crunja.state import RHS, Params, State

__all__ = ["rk4_step"]


def _add(state: State, scale: float, k: State) -> State:
    """Return ``state + scale · k`` field by field."""
    return jax.tree.map(lambda q, ki: q + scale * ki, state, k)


@register("time", "rk4")
def rk4_step(rhs: RHS, state: State, params: Params, t: jax.Array, dt: float) -> State:
    """Advance the state by one step of the classical Runge-Kutta scheme.

    Parameters
    ----------
    rhs : RHS
        The right-hand side ``rhs(state, params, t)``.
    state : State
        The fields at time ``t``.
    params : Params
        The parameters, passed to ``rhs`` unchanged.
    t : jax.Array
        The time at the start of the step, a 0-d array of the state's type (or a
        Python number).
    dt : float
        The time step, a Python ``float``. A ``numpy.float64`` or a float64 array
        would turn a float32 state into float64 when JAX's 64-bit switch is on.

    Returns
    -------
    State
        The fields at time ``t + dt``, with the names, shapes and types of
        ``state``.

    Notes
    -----
    ``rk4_step.imaginary_stability_limit`` is ``2√2``: the largest ``|λ| dt`` for
    which the amplification ``|1 + z + z²/2 + z³/6 + z⁴/24|`` with ``z = iλ dt``
    stays at most 1. The CFL check before a run reads it.
    ``rk4_step.rhs_evaluations`` is 4, one per stage; the progress lines of a run
    divide the time per step by it.
    """
    half = dt * 0.5
    # The four stages at t, t + dt/2, t + dt/2 and t + dt.
    k1 = rhs(state, params, t)
    k2 = rhs(_add(state, half, k1), params, t + half)
    k3 = rhs(_add(state, half, k2), params, t + half)
    k4 = rhs(_add(state, dt, k3), params, t + dt)
    # q + dt/6 (k1 + 2 k2 + 2 k3 + k4), per field.
    return jax.tree.map(
        lambda q, a, b, c, d: q + dt / 6.0 * (a + 2 * b + 2 * c + d),
        state,
        k1,
        k2,
        k3,
        k4,
    )


# Largest |λ dt| on the imaginary axis with |R(iλ dt)| <= 1: |R(iy)|² = 1 - y⁶/72
# + y⁸/576, which is 1 again at y = 2√2.
rk4_step.imaginary_stability_limit = 2 * math.sqrt(2)  # type: ignore[attr-defined]
# Four stages, one evaluation of the right-hand side each.
rk4_step.rhs_evaluations = 4  # type: ignore[attr-defined]
