"""The Gaussian pulse of a whole run against its exact solutions."""

import math

import numpy as np
import pytest
from helpers.exact import (
    gauss_pulse_free_space,
    gauss_pulse_modes,
    gauss_pulse_periodic,
)

import crunja
from crunja.settings import resolve_material

C0 = resolve_material(rho0=1.204, p0=101325.0, gamma=1.4).c0
AMPLITUDE = 10.0


def pulse_run(tmp_path, *, n, width, steps, precision):
    """Run a pulse in the middle of the unit box; return its data and exact pressure.

    Sixth-order derivatives, RK4, the tenth-order filter in every step, CFL number 0.5;
    ``width`` is the width of the pulse in grid spacings.
    """
    folder = crunja.run(
        {
            "equations": {"name": "linear_acoustic_p_u"},
            "material": {"rho0": 1.204, "p0": 101325.0, "gamma": 1.4},
            "geometry": {"n": list(n), "x_min": [0.0] * 3, "x_max": [1.0] * 3},
            "discretisation": {
                "diff": "explicit_central_o6",
                "time": "rk4",
                "precision": precision,
            },
            "filter": {"name": "explicit_central_o10"},
            "time": {"steps": steps, "cfl": 0.5},
            "initial_condition": {
                "name": "gauss_pulse",
                "amplitude": AMPLITUDE,
                "gauss_width": width,
            },
            "io": {"directory": str(tmp_path / f"n{n[0]}")},
        }
    )
    return crunja.read(folder, snapshots=-1)


def pulse(n, width):
    """Parameters of the exact solution of :func:`pulse_run`."""
    return {"amplitude": AMPLITUDE, "sigma": width / n, "c0": C0}


# --- the exact solutions --------------------------------------------------------------


def test_free_space_solution_limits():
    values = {"amplitude": 10.0, "sigma": 0.1, "c0": 340.0}
    r = np.linspace(0.0, 0.5, 11)
    start = gauss_pulse_free_space(r, 0.0, **values)
    np.testing.assert_allclose(start, 10 * np.exp(-((r / 0.1) ** 2)), rtol=1e-13)
    # The value at the centre is the limit of the formula next to it.
    for t in (1e-4, 5e-4):
        at_centre, next_to_it = gauss_pulse_free_space([0.0, 1e-6], t, **values)
        assert at_centre == pytest.approx(next_to_it, abs=1e-7)


@pytest.mark.parametrize("ct", [0.0, 0.25, 0.6])
def test_exact_solutions_agree(ct):
    # Unequal box lengths and a centre off the middle; at 0.6 the pulse has crossed the
    # faces and the periodic images matter.
    box, center = (1.0, 1.2, 0.9), (0.4, 0.7, 0.45)
    x = [np.arange(n) * length / n for n, length in zip((12, 10, 9), box, strict=True)]
    values = {"amplitude": 10.0, "sigma": 0.1, "c0": C0}
    images = gauss_pulse_periodic(
        *x, ct / C0, center=center, box=box, images=2, **values
    )
    modes = gauss_pulse_modes(x, ct / C0, center=center, box=box, **values)
    assert np.abs(images).max() > 0.1
    np.testing.assert_allclose(modes, images, rtol=0, atol=1e-9 * 10)


# --- the simulated pulse --------------------------------------------------------------


def test_gauss_pulse_matches_exact_solution(tmp_path, precision):
    data = pulse_run(tmp_path, n=(96,) * 3, width=10, steps=48, precision=precision)
    t = data.time[0]
    assert C0 * t == pytest.approx(0.25)
    exact = gauss_pulse_periodic(
        data.x1, data.x2, data.x3, t, center=[0.5] * 3, box=[1.0] * 3, **pulse(96, 10)
    )
    p = data.fields["pressure"][0]
    # Measured: 3.8e-6 of the amplitude in single, 3.7e-6 in double precision; the bound
    # is five times that.
    assert np.max(np.abs(p - exact)) < 1.9e-5 * AMPLITUDE

    # The pulse travels at the speed of sound: along +x1 from the centre the pressure is
    # largest at the same grid point as in the exact solution, near the radius c0 t.
    peak, exact_peak = (int(np.argmax(f[48:, 48, 48])) for f in (p, exact))
    assert peak == exact_peak
    assert exact_peak > 0.2 * 96


def test_gauss_pulse_in_2d_matches_exact_solution(tmp_path, precision):
    data = pulse_run(tmp_path, n=(96, 96, 1), width=10, steps=48, precision=precision)
    t = data.time[0]
    exact = gauss_pulse_modes(
        (data.x1, data.x2), t, center=[0.5] * 2, box=[1.0] * 2, **pulse(96, 10)
    )
    assert data.fields["pressure"].shape == (1, 96, 96, 1)
    p = data.fields["pressure"][0, :, :, 0]
    # Measured: 4.7e-6 of the amplitude in both precisions.
    assert np.max(np.abs(p - exact)) < 2.4e-5 * AMPLITUDE
    assert not data.fields["velocity_3"].any()
    # A 2D pulse is not the 3D one: the two exact solutions differ clearly.
    other = gauss_pulse_free_space(np.abs(data.x1 - 0.5), t, **pulse(96, 10))
    assert np.max(np.abs(p[:, 48] - other)) > 0.1 * AMPLITUDE


@pytest.mark.slow
@pytest.mark.requires_x64
def test_pulse_error_shrinks_under_refinement(tmp_path):
    # The same physical pulse, width 10/96 = 15/144 of the box, at the same end time.
    errors = {}
    for n, width, steps in ((96, 10, 48), (144, 15, 72)):
        data = pulse_run(
            tmp_path, n=(n,) * 3, width=width, steps=steps, precision="double"
        )
        t = data.time[0]
        assert C0 * t == pytest.approx(0.25)
        exact = gauss_pulse_periodic(
            data.x1, data.x2, data.x3, t,
            center=[0.5] * 3, box=[1.0] * 3, **pulse(n, width),
        )  # fmt: skip
        errors[n] = np.max(np.abs(data.fields["pressure"][0] - exact))
    # Between the order of RK4 in time, 4, and that of the stencil in space, 6.
    # Measured: 4.94.
    order = math.log(errors[96] / errors[144]) / math.log(144 / 96)
    assert 4 < order < 6
