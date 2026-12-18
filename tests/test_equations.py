import math

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from crunja import registry
from crunja.diff.explicit_central import make_diff_o6
from crunja.equations import EquationSet
from crunja.equations.linear_acoustic_p_u import LINEAR_ACOUSTIC_P_U
from crunja.geometry import coordinates, make_grid
from crunja.parallelism.single import make_fill_edge
from crunja.settings import Geometry, apply_precision, resolve_material
from crunja.state import zeros_state

EQ = LINEAR_ACOUSTIC_P_U
NAMES = ("pressure", "velocity_1", "velocity_2", "velocity_3")
MATERIAL = resolve_material()  # rho0 = 1.204, p0 = 101325, gamma = 1.4


def build(n, dtype=np.float32, x_max=(1.0, 1.0, 1.0)):
    grid = make_grid(Geometry(n, (0.0, 0.0, 0.0), x_max), dtype)
    diff = make_diff_o6(grid, make_fill_edge(grid))
    return grid, diff, EQ.make_rhs(grid, diff), EQ.make_params(MATERIAL, grid)


def mesh(grid):
    return jnp.meshgrid(*coordinates(grid), indexing="ij")


def state_of(grid, **fields):
    zero = jnp.zeros(grid.n, dtype=grid.dtype)
    return {name: jnp.asarray(fields.get(name, zero), grid.dtype) for name in NAMES}


def t0(grid):
    return jnp.zeros((), dtype=grid.dtype)


def test_is_registered():
    assert registry.get("equations", "linear_acoustic_p_u") is EQ
    assert isinstance(EQ, EquationSet)


def test_fields():
    assert tuple(f.name for f in EQ.fields) == NAMES
    assert tuple(f.unit for f in EQ.fields) == ("Pa", "m/s", "m/s", "m/s")
    assert all(f.position == (0.0, 0.0, 0.0) for f in EQ.fields)


def test_params(precision):
    dtype = apply_precision(precision)
    grid, *_ = build((8, 8, 8), dtype)
    params = EQ.make_params(MATERIAL, grid)
    assert set(params) == {"rho0", "c0"}
    for name in ("rho0", "c0"):
        assert params[name].shape == () and params[name].dtype == dtype
        assert float(params[name]) == pytest.approx(getattr(MATERIAL, name), rel=1e-6)


# o6 on 32 points per wavelength: truncation error about 2e-6 relative; float32
# adds rounding of about 1e-7 / dx relative.
TOLERANCE = {"single": 2e-4, "double": 1e-5}


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_momentum_term(precision, axis):
    # pressure = sin(k x_i): only velocity_i changes,
    # d velocity_i/dt = -k cos(k x_i) / rho0.
    grid, _, rhs, params = build((32, 32, 32), apply_precision(precision))
    x = mesh(grid)[axis]
    k = 2 * math.pi
    d = rhs(state_of(grid, pressure=jnp.sin(k * x)), params, t0(grid))
    scale = k / MATERIAL.rho0
    error = jnp.max(jnp.abs(d[NAMES[axis + 1]] + scale * jnp.cos(k * x)))
    assert float(error) < TOLERANCE[precision] * scale
    for name in NAMES:
        if name != NAMES[axis + 1]:
            assert not np.asarray(d[name]).any()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_divergence_term(precision, axis):
    # velocity_i = sin(k x_i): d pressure/dt = -rho0 c0² k cos(k x_i);
    # the velocities do not change.
    grid, _, rhs, params = build((32, 32, 32), apply_precision(precision))
    x = mesh(grid)[axis]
    k = 2 * math.pi
    name = NAMES[axis + 1]
    d = rhs(state_of(grid, **{name: jnp.sin(k * x)}), params, t0(grid))
    scale = MATERIAL.rho0 * MATERIAL.c0**2 * k
    exact = -scale * jnp.cos(k * x)
    assert float(jnp.max(jnp.abs(d["pressure"] - exact))) < TOLERANCE[precision] * scale
    for velocity in NAMES[1:]:
        assert not np.asarray(d[velocity]).any()


def test_matches_cruna_formula(precision):
    # CRUNA linear_acoustic_p_u: rhs_p = -rho0 * c0**2 * (a_x + a_y + a_z) and
    # rhs_u_i = -p_x_i / rho0, with the same derivative operator.
    grid, diff, rhs, params = build((11, 12, 13), apply_precision(precision))
    rng = np.random.default_rng(0)
    state = {n: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for n in NAMES}
    d = rhs(state, params, t0(grid))
    rho0, c0 = params["rho0"], params["c0"]
    div = (
        diff(state["velocity_1"], 0)
        + diff(state["velocity_2"], 1)
        + diff(state["velocity_3"], 2)
    )
    np.testing.assert_array_equal(np.asarray(d["pressure"]), -rho0 * c0**2 * div)
    for axis in range(3):
        np.testing.assert_array_equal(
            np.asarray(d[NAMES[axis + 1]]),
            np.asarray(-diff(state["pressure"], axis) / rho0),
        )


def test_params_are_used_not_captured():
    grid, _, rhs, params = build((16, 16, 16))
    x1, x2, _ = mesh(grid)
    state = state_of(
        grid, pressure=jnp.sin(2 * math.pi * x2), velocity_1=jnp.cos(2 * math.pi * x1)
    )
    base = rhs(state, params, t0(grid))
    faster = rhs(state, {**params, "c0": 2 * params["c0"]}, t0(grid))
    heavier = rhs(state, {**params, "rho0": 2 * params["rho0"]}, t0(grid))
    # d pressure/dt ~ rho0 c0², d velocity/dt ~ 1 / rho0; powers of two are exact.
    np.testing.assert_array_equal(
        np.asarray(faster["pressure"]), 4 * np.asarray(base["pressure"])
    )
    np.testing.assert_array_equal(
        np.asarray(heavier["pressure"]), 2 * np.asarray(base["pressure"])
    )
    np.testing.assert_array_equal(
        np.asarray(heavier["velocity_2"]), np.asarray(base["velocity_2"]) / 2
    )
    np.testing.assert_array_equal(
        np.asarray(faster["velocity_2"]), np.asarray(base["velocity_2"])
    )


def test_rhs_keeps_dtype_and_field_names(precision):
    grid, _, rhs, params = build((8, 9, 10), apply_precision(precision))
    d = rhs(state_of(grid, pressure=jnp.ones(grid.n)), params, t0(grid))
    assert tuple(sorted(d)) == tuple(sorted(NAMES))
    assert all(v.shape == grid.n and v.dtype == grid.dtype for v in d.values())


@pytest.mark.requires_x64
def test_float64_params_keep_a_float32_state_single():
    grid, _, rhs, params = build((8, 9, 10), np.float32)
    wide = {k: v.astype(np.float64) for k, v in params.items()}
    d = rhs(state_of(grid, pressure=jnp.ones(grid.n)), wide, t0(grid))
    assert all(v.dtype == np.float32 for v in d.values())


def test_rhs_in_2d(precision):
    # n3 = 1: the x3-derivative is zero, so velocity_3 never changes and does not
    # enter d pressure/dt.
    grid, _, rhs, params = build((32, 32, 1), apply_precision(precision))
    rng = np.random.default_rng(1)
    state = {n: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for n in NAMES}
    d = rhs(state, params, t0(grid))
    assert not np.asarray(d["velocity_3"]).any()
    other = {**state, "velocity_3": 5 * state["velocity_3"] + 1}
    np.testing.assert_array_equal(
        np.asarray(rhs(other, params, t0(grid))["pressure"]), np.asarray(d["pressure"])
    )


def test_works_under_jit(precision):
    grid, _, rhs, params = build((8, 9, 10), apply_precision(precision))
    rng = np.random.default_rng(2)
    state = {n: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for n in NAMES}
    jitted = jax.jit(rhs)(state, params, t0(grid))
    eager = rhs(state, params, t0(grid))
    for name in NAMES:
        assert jitted[name].dtype == grid.dtype
        # Compiled code may fuse operations: a few ulp of the largest value.
        scale = float(jnp.max(jnp.abs(eager[name])))
        np.testing.assert_allclose(
            np.asarray(jitted[name]), np.asarray(eager[name]), rtol=0, atol=1e-5 * scale
        )


@pytest.mark.requires_x64
def test_gradient_with_respect_to_params_and_state():
    grid, _, rhs, params = build((8, 9, 10), np.float64)
    rng = np.random.default_rng(3)
    state = {n: jnp.asarray(rng.standard_normal(grid.n)) for n in NAMES}

    def energy(state, params):
        d = rhs(state, params, t0(grid))
        return sum(jnp.sum(v**2) for v in d.values())

    jax.test_util.check_grads(energy, (state, params), order=1, modes=["rev"])


def test_gradient_with_respect_to_c0_under_jit(precision):
    # E = Σ w dp/dt = -rho0 c0² Σ w div u, so dE/dc0 = -2 rho0 c0 Σ w div u. Random
    # weights w, because on a periodic grid Σ div u itself cancels to rounding noise.
    grid, diff, rhs, params = build((8, 9, 10), apply_precision(precision))
    rng = np.random.default_rng(4)
    state = {n: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for n in NAMES}

    w = jnp.asarray(rng.standard_normal(grid.n), grid.dtype)

    def total(c0):
        return jnp.sum(w * rhs(state, {**params, "c0": c0}, t0(grid))["pressure"])

    grad = jax.jit(jax.grad(total))(params["c0"])
    div = sum(diff(state[NAMES[a + 1]], a) for a in range(3))
    expected = -2 * params["rho0"] * params["c0"] * jnp.sum(w * div)
    assert grad.dtype == grid.dtype
    np.testing.assert_allclose(float(grad), float(expected), rtol=1e-4)


def test_python_numbers_keep_the_grid_type(precision):
    grid, _, rhs, _ = build((8, 9, 10), apply_precision(precision))
    d = rhs(state_of(grid, pressure=jnp.ones(grid.n)), {"rho0": 1.2, "c0": 343.0}, 0)
    assert all(v.dtype == grid.dtype for v in d.values())


def test_accepts_the_zero_state_of_its_fields(precision):
    grid, _, rhs, params = build((8, 9, 10), apply_precision(precision))
    d = rhs(zeros_state(grid, EQ.fields), params, t0(grid))
    assert all(not np.asarray(v).any() for v in d.values())


@pytest.mark.parametrize("missing", ["rho0", "c0"])
def test_params_must_hold_rho0_and_c0(missing):
    grid, _, rhs, params = build((8, 9, 10))
    with pytest.raises(ValueError, match=f"missing: {missing}"):
        rhs(state_of(grid), {k: v for k, v in params.items() if k != missing}, 0)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda s: {k: v for k, v in s.items() if k != "velocity_2"},
            "missing: velocity_2",
        ),
        (lambda s: {**s, "density": s["pressure"]}, "unknown: density"),
    ],
)
def test_state_must_hold_exactly_the_fields(change, match):
    grid, _, rhs, params = build((8, 9, 10))
    with pytest.raises(ValueError, match=match):
        rhs(change(state_of(grid)), params, t0(grid))


def test_max_signal_speed_is_c0(precision):
    # Linear acoustics: every wave travels at c0, whatever the state.
    grid, _, _, params = build((8, 9, 10), apply_precision(precision))
    rng = np.random.default_rng(5)
    state = {n: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for n in NAMES}
    for s in (state, zeros_state(grid, EQ.fields)):
        speed = EQ.max_signal_speed(s, params)
        assert speed.shape == () and speed.dtype == grid.dtype
        assert float(speed) == float(params["c0"])


def test_max_signal_speed_follows_the_params():
    grid, _, _, params = build((8, 9, 10))
    state = zeros_state(grid, EQ.fields)
    faster = EQ.max_signal_speed(state, {**params, "c0": 2 * params["c0"]})
    assert float(faster) == 2 * float(params["c0"])


@pytest.mark.requires_x64
def test_max_signal_speed_keeps_the_type_of_the_state():
    grid, _, _, params = build((8, 9, 10), np.float32)
    wide = {k: v.astype(np.float64) for k, v in params.items()}
    assert EQ.max_signal_speed(zeros_state(grid, EQ.fields), wide).dtype == np.float32


def test_max_signal_speed_under_jit_and_grad(precision):
    grid, _, _, params = build((8, 9, 10), apply_precision(precision))
    state = zeros_state(grid, EQ.fields)
    assert float(jax.jit(EQ.max_signal_speed)(state, params)) == float(params["c0"])
    grad = jax.grad(lambda c0: EQ.max_signal_speed(state, {**params, "c0": c0}))
    assert float(grad(params["c0"])) == 1.0


def test_max_signal_speed_needs_c0():
    grid, _, _, params = build((8, 9, 10))
    with pytest.raises(ValueError, match="missing: c0"):
        EQ.max_signal_speed(zeros_state(grid, EQ.fields), {"rho0": params["rho0"]})


def test_symbols_of_the_fields():
    assert tuple(f.symbol for f in EQ.fields) == ("p'", "u_1", "u_2", "u_3")
