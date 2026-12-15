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


def gauss_pulse_free_space(r, t, *, amplitude, sigma, c0):
    """Return the pressure of a Gaussian pulse in 3D free space.

    The pulse starts from ``f(r) = amplitude exp(-r² / sigma²)`` with the air at rest;
    ``r`` is the distance to its centre. The solution is (Sakamoto, 2007, eq. 29)

        p = [(r - c0 t) f(r - c0 t) + (r + c0 t) f(r + c0 t)] / (2 r),

    and its limit at the centre is ``f(c0 t) (1 - 2 (c0 t)² / sigma²)``.
    """
    r = np.asarray(r, np.float64)
    ct = c0 * t

    def f(s):
        return amplitude * np.exp(-((s / sigma) ** 2))

    safe = np.where(r == 0, 1.0, r)
    travelling = ((r - ct) * f(r - ct) + (r + ct) * f(r + ct)) / (2 * safe)
    return np.where(r == 0, f(ct) * (1 - 2 * (ct / sigma) ** 2), travelling)


def gauss_pulse_periodic(x1, x2, x3, t, *, center, box, amplitude, sigma, c0, images=1):
    """Return the pressure of a Gaussian pulse in a periodic 3D box.

    The sum of the free-space solutions of the pulse and of its periodic images, up to
    ``images`` box lengths away in each direction. ``x1``, ``x2``, ``x3`` are the
    coordinates along the axes; the result has the shape ``(n1, n2, n3)``.
    """
    shifts = range(-images, images + 1)
    # Squared distance to each image, per axis: (x - center - m L)².
    d1, d2, d3 = (
        [(np.asarray(x, np.float64) - c - m * length) ** 2 for m in shifts]
        for x, c, length in zip((x1, x2, x3), center, box, strict=True)
    )
    pressure = np.zeros((len(x1), len(x2), len(x3)))
    for a in d1:
        for b in d2:
            for c in d3:
                r = np.sqrt(a[:, None, None] + b[None, :, None] + c[None, None, :])
                pressure += gauss_pulse_free_space(
                    r, t, amplitude=amplitude, sigma=sigma, c0=c0
                )
    return pressure


def gauss_pulse_modes(coords, t, *, center, box, amplitude, sigma, c0):
    """Return the pressure of a Gaussian pulse in a periodic box as a sum of modes.

    ``coords``, ``center`` and ``box`` have one entry per active axis, so the series
    holds in 1D, 2D and 3D, and for any time:

        p = Σ_k c_k cos(c0 |k| t) Π_i exp(i k_i (x_i - center_i)),
        c_k = amplitude Π_i (√π sigma / L_i) exp(-(k_i sigma / 2)²),
        k_i = 2π l_i / L_i,   l_i any integer.

    It is the series of Sakamoto (2007, eqs. 32-37) for a room with rigid walls,
    written with the modes of a periodic box. Modes with ``(k_i sigma / 2)² > 40`` are
    left out.
    """
    wavenumbers, waves = [], []
    weight = np.array(amplitude, np.float64)
    for x, c, length in zip(coords, center, box, strict=True):
        largest = int(np.sqrt(40) * length / (np.pi * sigma)) + 1
        k = 2 * np.pi * np.arange(-largest, largest + 1) / length
        k = k[(k * sigma / 2) ** 2 <= 40]
        wavenumbers.append(k)
        waves.append(np.exp(1j * np.outer(k, np.asarray(x, np.float64) - c)))
        factor = np.sqrt(np.pi) * sigma / length * np.exp(-((k * sigma / 2) ** 2))
        weight = np.multiply.outer(weight, factor)
    grids = np.meshgrid(*wavenumbers, indexing="ij")
    k_abs = np.sqrt(sum(k**2 for k in grids))
    modes = weight * np.cos(c0 * k_abs * t)
    # Sum over one axis of wavenumbers at a time; each sum puts its x axis last.
    for wave in waves:
        modes = np.tensordot(modes, wave, axes=(0, 0))
    return modes.real
