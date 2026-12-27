import math
import warnings

import jax
import numpy as np
import pytest

from crunja import registry
from crunja.equations.linear_acoustic_p_u import FIELDS, LINEAR_ACOUSTIC_P_U
from crunja.geometry import coordinates, make_grid
from crunja.initial_condition import InitialCondition
from crunja.initial_condition.gauss_pulse import gauss_pulse
from crunja.settings import (
    Geometry,
    SettingsError,
    apply_precision,
    load_settings,
    resolve_material,
)
from crunja.state import FieldSpec


def grid_of(n, dtype=np.float32, x_min=(0.0, 0.0, 0.0), x_max=(1.0, 1.0, 1.0)):
    return make_grid(Geometry(n, x_min, x_max), dtype)


EQ = LINEAR_ACOUSTIC_P_U
PARAMS: dict = {}  # the pulse does not read the background state yet


def with_fields(fields):
    """A test equation set with other fields than the linear acoustic one."""
    return EQ._replace(fields=tuple(fields))


def quiet(grid, equations=EQ, options=None):
    """The pulse without the warning about its width."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return gauss_pulse(grid, equations, PARAMS, {} if options is None else options)


def test_is_registered():
    assert registry.get("initial_condition", "gauss_pulse") is gauss_pulse
    block: InitialCondition = gauss_pulse
    assert callable(block)


def test_peak_value_and_position(precision):
    # The centre (0.5, 0.5, 0.5) is a grid node of n = 96: the maximum is the
    # amplitude there, and one sigma away along x1 the value is amplitude / e.
    grid = grid_of((96, 96, 96), apply_precision(precision))
    p = np.asarray(quiet(grid)["pressure"], np.float64)
    i = (48, 48, 48)
    assert np.unravel_index(np.argmax(p), p.shape) == i
    assert p[i] == pytest.approx(10.0, rel=1e-6)
    sigma = 10 / 96  # 10 grid spacings
    assert p[48 + 10, 48, 48] == pytest.approx(10.0 / math.e, rel=1e-6)
    assert sigma == pytest.approx(10 * grid.dx[0])


def test_defaults():
    # amplitude 10, gauss_width 10, centre in the middle of the box.
    grid = grid_of(
        (40, 40, 40), np.float32, x_min=(-1.0, 0.0, 2.0), x_max=(1.0, 2.0, 4.0)
    )
    defaults = np.asarray(quiet(grid)["pressure"])
    explicit = np.asarray(
        quiet(
            grid,
            options={"amplitude": 10.0, "gauss_width": 10, "center": [0.0, 1.0, 3.0]},
        )["pressure"]
    )
    np.testing.assert_array_equal(defaults, explicit)
    assert defaults.max() == pytest.approx(10.0, rel=1e-6)


def test_matches_the_formula(precision):
    # p = amplitude exp(-r² / sigma²), r the shortest periodic distance (a reference
    # built here with NumPy in double precision).
    dtype = apply_precision(precision)
    grid = grid_of((20, 24, 28), dtype, x_max=(1.0, 1.2, 1.4))
    options = {"amplitude": 3.0, "gauss_width": 2.5, "center": [0.9, 0.1, 0.7]}
    p = np.asarray(quiet(grid, options=options)["pressure"], np.float64)
    sigma = 2.5 * max(grid.dx)
    axes = []
    for x_min, x_max, dx, n, c in zip(
        grid.x_min, grid.x_max, grid.dx, grid.n, options["center"], strict=True
    ):
        d = np.abs(x_min + np.arange(n) * dx - c)
        axes.append(np.minimum(d, (x_max - x_min) - d))
    r2 = (
        axes[0][:, None, None] ** 2
        + axes[1][None, :, None] ** 2
        + axes[2][None, None, :] ** 2
    )
    expected = 3.0 * np.exp(-r2 / sigma**2)
    tolerance = 1e-6 if dtype == np.float32 else 1e-14
    np.testing.assert_allclose(p, expected, rtol=0, atol=tolerance * 3.0)


def test_sigma_uses_largest_spacing():
    # n = (96, 96, 48) on the unit cube: sigma = 10 / 48, the same in every direction,
    # so the pulse is spherical in physical space.
    grid = grid_of((96, 96, 48))
    p = np.asarray(quiet(grid)["pressure"], np.float64)
    sigma = 10 / 48
    centre = (48, 48, 24)
    assert p[centre] == pytest.approx(10.0, rel=1e-6)
    # Points at the same physical distance 10/48 along x1 (20 nodes) and x3 (10 nodes).
    assert p[48 + 20, 48, 24] == pytest.approx(10.0 * math.exp(-1.0), rel=1e-5)
    assert p[48, 48, 24 + 10] == pytest.approx(10.0 * math.exp(-1.0), rel=1e-5)
    assert sigma == pytest.approx(10 * max(grid.dx))


def test_periodic_distance():
    # Centre at x_min: the first node and the last node along x1 lie one spacing
    # from the centre on either side, so their values are equal.
    grid = grid_of((32, 32, 32))
    p = np.asarray(quiet(grid, options={"center": [0.0, 0.5, 0.5]})["pressure"])
    assert p[0, 16, 16] == pytest.approx(10.0, rel=1e-6)
    assert p[1, 16, 16] == pytest.approx(p[-1, 16, 16], rel=1e-6)
    assert p[2, 16, 16] == pytest.approx(p[-2, 16, 16], rel=1e-6)


def test_centre_on_the_upper_corner_is_the_lower_corner():
    grid = grid_of((32, 32, 32))
    a = np.asarray(quiet(grid, options={"center": [0.0, 0.5, 0.5]})["pressure"])
    b = np.asarray(quiet(grid, options={"center": [1.0, 0.5, 0.5]})["pressure"])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


def test_other_fields_zero_and_dtype(precision):
    dtype = apply_precision(precision)
    grid = grid_of((16, 16, 16), dtype)
    state = quiet(grid)
    assert set(state) == {f.name for f in FIELDS}
    for name, value in state.items():
        assert value.shape == grid.n and value.dtype == dtype
        if name != "pressure":
            assert not np.asarray(value).any()


def test_warns_when_pulse_too_wide():
    # n = 64³, gauss_width 10: sigma = 10/64, 4 sigma = 0.625 > half the box (0.5).
    with pytest.warns(UserWarning, match="does not fit"):
        gauss_pulse(grid_of((64, 64, 64)), EQ, PARAMS, {})


def test_no_warning_when_the_pulse_fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        gauss_pulse(grid_of((96, 96, 96)), EQ, PARAMS, {"gauss_width": 10})


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"center": [1.5, 0.5, 0.5]}, r"^initial_condition\.center: .*x1"),
        ({"center": [0.5, -0.1, 0.5]}, r"^initial_condition\.center: .*x2"),
        ({"center": [0.5, 0.5]}, r"^initial_condition\.center: "),
        ({"center": [0.5, 0.5, "a"]}, r"^initial_condition\.center: "),
        ({"center": [0.5, 0.5, float("nan")]}, r"^initial_condition\.center: "),
        ({"center": 0.5}, r"^initial_condition\.center: "),
        ({"gauss_width": 0}, r"^initial_condition\.gauss_width: "),
        ({"gauss_width": -1.0}, r"^initial_condition\.gauss_width: "),
        ({"gauss_width": True}, r"^initial_condition\.gauss_width: "),
        ({"amplitude": float("inf")}, r"^initial_condition\.amplitude: "),
        ({"amplitude": "10"}, r"^initial_condition\.amplitude: "),
        ({"amplitude": 10**400}, r"^initial_condition\.amplitude: "),
        ({"gauss_width": float("nan")}, r"^initial_condition\.gauss_width: "),
        ({"gauss_width": float("inf")}, r"^initial_condition\.gauss_width: "),
        ({"center": [0.5, 0.5, float("inf")]}, r"^initial_condition\.center: "),
        ({"center": [0.5, True, 0.5]}, r"^initial_condition\.center: "),
        ({"center": [10**400, 0.5, 0.5]}, r"^initial_condition\.center: "),
        ({"center": bytearray(b"abc")}, r"^initial_condition\.center: "),
        ({"center": [0.5, 0.5, 1.01]}, r"^initial_condition\.center: .*x3"),
        ({"amplitude": 1e300}, r"^initial_condition\.amplitude: .*not finite"),
    ],
)
def test_errors(options, match):
    with pytest.raises(SettingsError, match=match):
        quiet(grid_of((32, 32, 32)), options=options)


def test_negative_amplitude_gives_the_mirrored_pulse():
    grid = grid_of((32, 32, 32))
    pulse = np.asarray(quiet(grid, options={"amplitude": 3.0})["pressure"])
    mirrored = np.asarray(quiet(grid, options={"amplitude": -3.0})["pressure"])
    assert mirrored.min() == -3.0
    np.testing.assert_array_equal(mirrored, -pulse)


def test_amplitude_zero_gives_a_field_at_rest():
    state = quiet(grid_of((32, 32, 32)), options={"amplitude": 0})
    assert not np.any(state["pressure"])


@pytest.mark.parametrize("amplitude", [1e39, -1e39])
def test_amplitude_beyond_the_range_of_single_precision(amplitude):
    with pytest.raises(SettingsError, match=r"^initial_condition\.amplitude.*float32"):
        quiet(grid_of((32, 32, 32), np.float32), options={"amplitude": amplitude})


def test_needs_a_pressure_field():
    fields = (FieldSpec("density", (0.0, 0.0, 0.0), "kg/m³"),)
    with pytest.raises(SettingsError, match=r"^initial_condition\.name: .*pressure"):
        quiet(grid_of((32, 32, 32)), equations=with_fields(fields))


def test_pulse_in_2d(precision):
    # n3 = 1: the pulse is a circle in x1, x2; the x3 entries of the centre, the
    # spacing and the box length play no part (MDR-0021).
    dtype = apply_precision(precision)
    flat = grid_of((96, 96, 1), dtype)
    p = np.asarray(quiet(flat)["pressure"])
    assert p.shape == (96, 96, 1)
    assert p.max() == pytest.approx(10.0, rel=1e-6)
    assert p[48 + 10, 48, 0] == pytest.approx(10.0 / math.e, rel=1e-6)  # sigma = 10/96
    other = grid_of((96, 96, 1), dtype, x_min=(0.0, 0.0, -5.0), x_max=(1.0, 1.0, 7.0))
    q = np.asarray(quiet(other, options={"center": [0.5, 0.5, 123.0]})["pressure"])
    np.testing.assert_array_equal(p, q)


def test_pulse_in_1d():
    grid = grid_of((64, 1, 1))
    p = np.asarray(quiet(grid, options={"gauss_width": 4})["pressure"])
    assert p[32, 0, 0] == pytest.approx(10.0, rel=1e-6)
    assert p[36, 0, 0] == pytest.approx(10.0 / math.e, rel=1e-6)


def test_no_active_axis_is_an_error():
    with pytest.raises(SettingsError, match=r"^geometry\.n: "):
        quiet(grid_of((1, 1, 1)))


def test_follows_the_position_of_the_pressure_field():
    # A pressure field half a cell off along x1 is evaluated at x_min + (i + 1/2) dx.
    grid = grid_of((32, 32, 32))
    shifted = (FieldSpec("pressure", (0.5, 0.0, 0.0), "Pa"), *FIELDS[1:])
    p = np.asarray(
        quiet(
            grid,
            equations=with_fields(shifted),
            options={"center": [0.5 + 0.5 / 32, 0.5, 0.5]},
        )["pressure"]
    )
    assert p[16, 16, 16] == pytest.approx(10.0, rel=1e-6)


def test_coordinates_agree_with_the_grid(precision):
    # The pulse is evaluated at the grid's coordinates: the maximum of a pulse
    # centred on node i lies on node i.
    dtype = apply_precision(precision)
    grid = grid_of((30, 20, 10), dtype, x_min=(0.1, -0.3, 2.0), x_max=(0.8, 1.1, 3.0))
    x1, x2, x3 = (np.asarray(x, np.float64) for x in coordinates(grid))
    centre = [float(x1[7]), float(x2[13]), float(x3[4])]
    p = np.asarray(
        quiet(grid, options={"center": centre, "gauss_width": 2})["pressure"]
    )
    assert np.unravel_index(np.argmax(p), p.shape) == (7, 13, 4)


def test_options_as_they_come_from_the_settings(minimal_settings):
    # load_settings freezes lists to tuples and keeps TOML integers as int.
    minimal_settings["geometry"]["n"] = [32, 32, 32]
    minimal_settings["initial_condition"].update(
        {"center": [0, 1, 0], "amplitude": 3, "gauss_width": 2}
    )
    options = load_settings(minimal_settings).initial_condition.options
    assert isinstance(options["center"], tuple)
    p = np.asarray(gauss_pulse(grid_of((32, 32, 32)), EQ, PARAMS, options)["pressure"])
    assert p[0, 0, 0] == pytest.approx(3.0, rel=1e-6)  # (0, 1, 0) is the node (0, 0, 0)


def test_numpy_numbers_are_accepted():
    options = {
        "amplitude": np.float32(2.0),
        "gauss_width": np.int64(3),
        "center": np.array([0.5, 0.5, 0.5]),
    }
    p = np.asarray(quiet(grid_of((32, 32, 32)), options=options)["pressure"])
    assert p.max() == pytest.approx(2.0, rel=1e-6)


def test_warning_ignores_inactive_axes():
    # 2D run with a box only 1 mm long along x3: the pulse fits in x1 and x2.
    grid = grid_of((96, 96, 1), x_max=(1.0, 1.0, 1e-3))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        gauss_pulse(grid, EQ, PARAMS, {})


def test_warning_names_the_numbers():
    with pytest.warns(
        UserWarning,
        match=r"4 sigma = 0\.625 m exceeds half the shortest box length, 0\.5 m",
    ):
        gauss_pulse(grid_of((64, 64, 64)), EQ, PARAMS, {})


@pytest.mark.parametrize("axis", [1, 2])
def test_follows_the_position_along_each_axis(axis):
    grid = grid_of((32, 32, 32))
    position = [0.0, 0.0, 0.0]
    position[axis] = 0.5
    centre = [0.5, 0.5, 0.5]
    centre[axis] += 0.5 / 32
    shifted = (FieldSpec("pressure", tuple(position), "Pa"), *FIELDS[1:])
    p = np.asarray(
        quiet(grid, equations=with_fields(shifted), options={"center": centre})[
            "pressure"
        ]
    )
    assert p[16, 16, 16] == pytest.approx(10.0, rel=1e-6)


def test_returns_jax_arrays():
    state = quiet(grid_of((16, 16, 16)))
    assert all(isinstance(v, jax.Array) for v in state.values())


def test_takes_the_equations_and_their_params(precision):
    # As build will call it: the equation set and its background state.
    grid = grid_of((32, 32, 32), apply_precision(precision))
    params = EQ.make_params(resolve_material(), grid)
    state = gauss_pulse(grid, EQ, params, {"gauss_width": 3})
    assert set(state) == {f.name for f in EQ.fields}
    assert float(state["pressure"].max()) == pytest.approx(10.0, rel=1e-6)
