"""Linear acoustic equations for pressure and velocity.

Without flow and with a constant background state, the linear acoustic equations
are [1]_, eq. (2),

    ∂p/∂t   = -rho0 c0² (∂u_1/∂x_1 + ∂u_2/∂x_2 + ∂u_3/∂x_3),
    ∂u_i/∂t = -(1 / rho0) ∂p/∂x_i,   i = 1, 2, 3,

with ``p`` the pressure perturbation, ``u_i`` the velocity, ``rho0`` the density
and ``c0`` the speed of sound of the background state. ``rho0`` and ``c0`` are
parameters of the right-hand side, not constants of the code, so gradients can be
taken with respect to them. They are independent inputs: a gradient with respect to
``rho0`` keeps ``c0`` fixed. In a 2D run (one grid point along ``x3``) the derivative
along ``x3`` is zero, so ``velocity_3`` never changes and does not act on the pressure.

Compared with CRUNA: the equations are its ``linear_acoustic_p_u`` without boundary
and force terms, evaluated in the same order. CRUNA computes
``c0 = sqrt(gamma p0 / rho0)`` inside its right-hand side, so there a change of
``rho0`` at fixed ``p0`` also changes ``c0``.

References
----------
.. [1] A. Hölter, S. Weinzierl and M. Lemke, "Finite difference time domain
   discretization for room acoustic simulation based on the non-linear Euler
   equations", Acta Acustica 8, 75 (2024), https://doi.org/10.1051/aacus/2024071.
   Eq. (2).
"""

import jax
import jax.numpy as jnp

from crunja.diff import Diff
from crunja.equations.base import EquationSet
from crunja.geometry import Grid
from crunja.registry import register
from crunja.settings import Material
from crunja.state import RHS, FieldSpec, Params, State

__all__ = ["LINEAR_ACOUSTIC_P_U", "make_params", "make_rhs", "max_signal_speed"]

_COLLOCATED = (0.0, 0.0, 0.0)
FIELDS = (
    FieldSpec("pressure", _COLLOCATED, "Pa", "p'"),
    FieldSpec("velocity_1", _COLLOCATED, "m/s", "u_1"),
    FieldSpec("velocity_2", _COLLOCATED, "m/s", "u_2"),
    FieldSpec("velocity_3", _COLLOCATED, "m/s", "u_3"),
)
_NAMES = frozenset(f.name for f in FIELDS)


def make_params(material: Material, grid: Grid) -> Params:
    """Return the parameters of the right-hand side.

    Parameters
    ----------
    material : Material
        The background state.
    grid : Grid
        The grid; its type is the type of the parameters.

    Returns
    -------
    Params
        ``{"rho0": density in kg/m³, "c0": speed of sound in m/s}``, each a 0-d
        array of type ``grid.dtype``.
    """
    return {
        "rho0": jnp.asarray(material.rho0, dtype=grid.dtype),
        "c0": jnp.asarray(material.c0, dtype=grid.dtype),
    }


def make_rhs(grid: Grid, diff: Diff) -> RHS:
    """Make the right-hand side of the linear acoustic equations.

    Parameters
    ----------
    grid : Grid
        The grid.
    diff : Diff
        The derivative operator, ``diff(f, axis)``.

    Returns
    -------
    RHS
        ``rhs(state, params, t)``: the time derivative of ``pressure`` and
        ``velocity_1`` to ``velocity_3``, in the type of the grid. ``t`` is not
        used; the equations do not depend on time.

    Raises
    ------
    ValueError
        From ``rhs``, if the state does not hold exactly these four fields (other
        fields are refused on purpose, so that a misspelt field cannot be ignored),
        or ``params`` lacks ``rho0`` or ``c0``.
    """

    def rhs(state: State, params: Params, t: jax.Array) -> State:
        # These checks run while JAX compiles the step, not in every time step.
        if set(state) != _NAMES:
            missing = ", ".join(sorted(_NAMES - set(state))) or "none"
            unknown = ", ".join(sorted(set(state) - _NAMES)) or "none"
            raise ValueError(
                f"the state must hold the fields of linear_acoustic_p_u; "
                f"missing: {missing}; unknown: {unknown}"
            )
        absent = sorted({"rho0", "c0"} - set(params))
        if absent:
            raise ValueError(
                f"the parameters of linear_acoustic_p_u must hold rho0 and c0; "
                f"missing: {', '.join(absent)}"
            )
        # The parameters take the type of the grid, so a float64 parameter cannot
        # turn a float32 state into float64.
        rho0 = jnp.asarray(params["rho0"]).astype(grid.dtype)
        c0 = jnp.asarray(params["c0"]).astype(grid.dtype)
        p = state["pressure"]
        u = (state["velocity_1"], state["velocity_2"], state["velocity_3"])
        # Mass equation: ∂p/∂t = -rho0 c0² div u.
        div_u = diff(u[0], 0) + diff(u[1], 1) + diff(u[2], 2)
        dp = -rho0 * c0**2 * div_u
        # Momentum equations: ∂u_i/∂t = -(∂p/∂x_i) / rho0.
        du = [-diff(p, axis) / rho0 for axis in range(3)]
        return {
            "pressure": dp,
            "velocity_1": du[0],
            "velocity_2": du[1],
            "velocity_3": du[2],
        }

    return rhs


def max_signal_speed(state: State, params: Params) -> jax.Array:
    """Return the largest signal speed: the speed of sound ``c0``.

    Without flow every wave travels at ``c0``, whatever the state (CRUNA's
    ``max(|u| + c)`` with ``u = 0``).

    Parameters
    ----------
    state : State
        The fields; only the type of ``pressure`` is used.
    params : Params
        The parameters; ``c0`` is used.

    Returns
    -------
    jax.Array
        ``c0`` in m/s, a 0-d array of the type of ``state["pressure"]``.

    Raises
    ------
    ValueError
        If ``params`` lacks ``c0``.
    """
    if "c0" not in params:
        raise ValueError(
            "the parameters of linear_acoustic_p_u must hold c0; missing: c0"
        )
    return jnp.asarray(params["c0"]).astype(state["pressure"].dtype)


# An equation set is an object, not a function, so register is called instead of written
# as a decorator.
LINEAR_ACOUSTIC_P_U = register("equations", "linear_acoustic_p_u")(
    EquationSet(
        fields=FIELDS,
        make_params=make_params,
        make_rhs=make_rhs,
        max_signal_speed=max_signal_speed,
    )
)
"""The linear acoustic equations for pressure and velocity, as an equation set."""
