"""Gaussian pressure pulse in a periodic box.

The pressure at the start of the run is [1]_, eq. (27),

    p = amplitude · exp(-r² / sigma²),   sigma = gauss_width · max(dx),

and every other field is zero. ``r`` is the distance to the centre, the shortest
periodic one, so a pulse near a face is not cut; v0.1.0 knows only boxes that are
periodic in every direction. ``sigma`` is ``gauss_width`` grid spacings, of the
largest spacing when the spacings differ, so the pulse is round in physical space.
In a 2D or 1D run (axes with one grid point) the distance, the spacing and the box
length are taken over the active axes only, so a 2D pulse is a circle with the full
amplitude at its centre.

CRUNA's case ``usr/unit_test/acoustic_gauss_pulse`` writes the same pulse as
``amplitude · exp(-r² / radius)``: its ``init.radius`` is ``sigma²`` here.

Options of the ``[initial_condition]`` section:

- ``center``: three coordinates in m, default the middle of the box; along an active
  axis inside the box ``[x_min, x_max]``;
- ``amplitude``: in Pa, default 10; a negative one gives a pulse of low pressure;
- ``gauss_width``: the width in grid spacings, > 0, default 10; a width well below
  one spacing gives a pulse the grid cannot resolve, without a warning.

References
----------
.. [1] S. Sakamoto, "Phase-error analysis of high-order finite difference time
   domain scheme and its influence on calculation results of impulse response in
   closed sound field", Acoustical Science and Technology 28(5), 295-309 (2007),
   https://doi.org/10.1250/ast.28.295. Eq. (27).
"""

import warnings
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from crunja._checks import as_float, triple
from crunja.equations import EquationSet
from crunja.geometry import Grid
from crunja.registry import register
from crunja.settings import AXES, SettingsError, positive_number
from crunja.state import Params, State, zeros_state

__all__ = ["gauss_pulse"]


def _center(options: Mapping[str, Any], grid: Grid) -> tuple[float, float, float]:
    middle = tuple((a + b) / 2 for a, b in zip(grid.x_min, grid.x_max, strict=True))
    value = options.get("center", middle)
    center = triple(value, as_float)
    if center is None:
        raise SettingsError(
            f"initial_condition.center: must be three numbers, not {value!r}"
        )
    for name, c, a, b, active in zip(
        AXES, center, grid.x_min, grid.x_max, grid.active, strict=True
    ):
        if active and not a <= c <= b:
            raise SettingsError(
                f"initial_condition.center: {c!r} lies outside the box in {name}, "
                f"[{a!r}, {b!r}]"
            )
    return center


@register("initial_condition", "gauss_pulse")
def gauss_pulse(
    grid: Grid,
    equations: EquationSet,
    params: Params,
    options: Mapping[str, Any],
) -> State:
    """Make a Gaussian pressure pulse with all other fields zero.

    Parameters
    ----------
    grid : Grid
        The grid; the box is periodic in every direction.
    equations : EquationSet
        The equations; one of their fields must be ``pressure``, which holds the
        pulse as a pressure perturbation, as in the linear acoustic equations.
    params : Params
        The background state of the equations. Not used yet; equations whose state
        holds full quantities, such as the Euler equations, will need it to add the
        pulse to the background.
    options : Mapping
        ``center``, ``amplitude`` and ``gauss_width``, see the module.

    Returns
    -------
    State
        One array of shape ``grid.n`` and type ``grid.dtype`` per field of
        ``equations``.

    Raises
    ------
    SettingsError
        If an option is invalid, the centre lies outside the box along an active axis,
        there is no field ``pressure``, or the grid has no active axis.

    Warns
    -----
    UserWarning
        If the pulse does not fit the box: half the shortest active box length is
        less than ``4 * sigma``.
    """
    by_name = {f.name: f for f in equations.fields}
    if "pressure" not in by_name:
        raise SettingsError(
            "initial_condition.name: gauss_pulse needs a field named pressure; the "
            f"equations have {', '.join(by_name) or 'none'}"
        )
    active = [axis for axis in range(3) if grid.active[axis]]
    if not active:
        raise SettingsError(
            f"geometry.n: {grid.n} has no axis with more than one point"
        )
    value = options.get("amplitude", 10.0)
    amplitude = as_float(value)
    if amplitude is None:
        raise SettingsError(
            f"initial_condition.amplitude: must be a finite number, not {value!r}"
        )
    gauss_width = positive_number(
        options.get("gauss_width", 10.0), "initial_condition.gauss_width"
    )
    center = _center(options, grid)

    # sigma = gauss_width · largest spacing of the active axes.
    sigma = gauss_width * max(grid.dx[axis] for axis in active)
    lengths = [grid.x_max[axis] - grid.x_min[axis] for axis in active]
    # At 4 sigma the pulse has fallen to exp(-16) = 1e-7 of its peak, about the rounding
    # error of single precision.
    if min(lengths) / 2 < 4 * sigma:
        warnings.warn(
            f"the Gaussian pulse does not fit the box: 4 sigma = {4 * sigma:.4g} m "
            f"exceeds half the shortest box length, {min(lengths) / 2:.4g} m",
            UserWarning,
            stacklevel=2,
        )

    # exp(-r²/sigma²) = Π over the active axes of exp(-d_i²/sigma²), with d_i the
    # shortest periodic distance, d = |x - c|, then min(d, L - d); one factor per
    # axis (as CRUNA), multiplied out in double precision and rounded once.
    position = by_name["pressure"].position
    pressure = np.full((1, 1, 1), amplitude)
    for axis in active:
        x = (
            grid.x_min[axis]
            + (np.arange(grid.n[axis]) + position[axis]) * grid.dx[axis]
        )
        d = np.abs(x - center[axis])
        d = np.minimum(d, (grid.x_max[axis] - grid.x_min[axis]) - d)
        shape = [1, 1, 1]
        shape[axis] = grid.n[axis]
        pressure = pressure * np.exp(-((d / sigma) ** 2)).reshape(shape)
    pressure = np.broadcast_to(pressure, grid.n)
    # The peak is the amplitude: it must be representable in the grid's type.
    largest = float(np.finfo(grid.dtype).max)
    if not np.isfinite(pressure).all() or abs(amplitude) > largest:
        raise SettingsError(
            f"initial_condition.amplitude: {amplitude!r} with gauss_width "
            f"{gauss_width!r} gives values that are not finite in {grid.dtype}"
        )
    rounded = jnp.asarray(pressure, dtype=grid.dtype)

    state = zeros_state(grid, equations.fields)
    state["pressure"] = rounded
    return state
