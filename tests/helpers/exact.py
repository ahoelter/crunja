"""Exact solutions the tests compare against."""

import numpy as np


def plane_wave(x, t, *, amplitude, k, rho0, c0):
    """Return pressure and velocity of a plane wave travelling towards +x.

    ``pressure = amplitude sin(k x - c0 k t)`` and ``velocity = pressure / (rho0 c0)``;
    ``x`` is the coordinate along the direction of travel and ``velocity`` the
    component in that direction.
    """
    pressure = amplitude * np.sin(k * np.asarray(x, np.float64) - c0 * k * t)
    return pressure, pressure / (rho0 * c0)
