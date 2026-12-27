import math

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from crunja import registry
from crunja.filter import filter_coefficients
from crunja.filter.pade_central import (
    make_explicit_filter_o2,
    make_explicit_filter_o4,
    make_explicit_filter_o6,
    make_explicit_filter_o8,
    make_explicit_filter_o10,
)
from crunja.geometry import coordinates, make_grid
from crunja.parallelism.single import make_fill_edge
from crunja.settings import Geometry, SettingsError, apply_precision

ORDERS = [
    ("explicit_central_o2", 2, make_explicit_filter_o2),
    ("explicit_central_o4", 4, make_explicit_filter_o4),
    ("explicit_central_o6", 6, make_explicit_filter_o6),
    ("explicit_central_o8", 8, make_explicit_filter_o8),
    ("explicit_central_o10", 10, make_explicit_filter_o10),
]


def build(make, n, dtype=np.float32, options=None, x_max=(1.0, 1.0, 1.0)):
    grid = make_grid(Geometry(n, (0.0, 0.0, 0.0), x_max), dtype)
    return grid, make({} if options is None else options, grid, make_fill_edge(grid))


def mesh(grid):
    return jnp.meshgrid(*coordinates(grid), indexing="ij")


def expected_coefficients(order, a):
    """Gaitonde & Visbal (2000), Table 1, written out for alpha = a."""
    return {
        2: (1 / 2 + a, 1 / 2 + a),
        4: (5 / 8 + 3 * a / 4, 1 / 2 + a, -1 / 8 + a / 4),
        6: (11 / 16 + 5 * a / 8, 15 / 32 + 17 * a / 16, -3 / 16 + 3 * a / 8,
            1 / 32 - a / 16),
        8: ((93 + 70 * a) / 128, (7 + 18 * a) / 16, (-7 + 14 * a) / 32,
            1 / 16 - a / 8, -1 / 128 + a / 64),
        10: ((193 + 126 * a) / 256, (105 + 302 * a) / 256, 15 * (-1 + 2 * a) / 64,
             45 * (1 - 2 * a) / 512, 5 * (-1 + 2 * a) / 256, (1 - 2 * a) / 512),
    }[order]  # fmt: skip


@pytest.mark.parametrize("order", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("alpha", [0.0, 0.35, -0.2, 0.5])
def test_coefficients_follow_table_1(order, alpha):
    assert filter_coefficients(order, alpha) == pytest.approx(
        expected_coefficients(order, alpha)
    )


@pytest.mark.parametrize("order", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("alpha", [0.0, 0.25, -0.3, 0.35, 0.5])
def test_coefficients_have_the_properties_of_the_filter(order, alpha):
    # Independent of the transcription of Table 1: with T(ω) = Σ a_n cos(nω) /
    # (1 + 2α cos ω), the filter keeps constants (T(0) = 1), removes the odd-even
    # mode (T(π) = 0) and is of order 2N: Σ_n a_n n^(2k) = 2α for k = 1 .. N-1,
    # but not for k = N.
    a = filter_coefficients(order, alpha)
    n_max = order // 2
    assert sum(a) == pytest.approx(1 + 2 * alpha, abs=1e-14)
    assert sum(c * (-1) ** n for n, c in enumerate(a)) == pytest.approx(0, abs=1e-14)
    for k in range(1, n_max):
        moment = sum(c * n ** (2 * k) for n, c in enumerate(a))
        assert moment == pytest.approx(2 * alpha, abs=1e-12)
    moment = sum(c * n ** (2 * n_max) for n, c in enumerate(a))
    if alpha != 0.5:  # alpha = 0.5 is the identity: a_n = 0 for n >= 2
        assert moment != pytest.approx(2 * alpha, abs=1e-9)


@pytest.mark.parametrize("order", [2, 4, 6, 8, 10])
def test_coefficients_at_alpha_zero(order):
    a = filter_coefficients(order)
    assert len(a) == order // 2 + 1
    # Constants pass (transfer function 1 at zero wavenumber) ...
    assert sum(a) == 1.0
    # ... and the odd-even mode is removed (transfer function 0 at the grid scale).
    assert sum(c * (-1) ** n for n, c in enumerate(a)) == 0.0


def test_o6_matches_cruna():
    assert filter_coefficients(6) == (11 / 16, 15 / 32, -3 / 16, 1 / 32)


@pytest.mark.parametrize(
    ("order", "alpha"), [(3, 0.0), (12, 0.0), (6.0, 0.0), (True, 0.0), (6, 0.6),
                         (6, -0.5), (6, float("nan")), (6, "0")]
)  # fmt: skip
def test_coefficients_refuse_invalid_arguments(order, alpha):
    with pytest.raises(ValueError, match="order|alpha"):
        filter_coefficients(order, alpha)


def test_coefficients_take_a_numpy_number():
    # Computed in double precision; 0.3 is not a number single precision holds exactly.
    alpha = np.float32(0.3)
    found = filter_coefficients(6, alpha)
    assert [type(a) for a in found] == [float] * 4
    assert found == filter_coefficients(6, float(alpha))


@pytest.mark.parametrize("alpha", [False, True])
def test_coefficients_refuse_bool_alpha(alpha):
    with pytest.raises(ValueError, match="alpha must be a number"):
        filter_coefficients(6, alpha)


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_constant_untouched(precision, name, order, make):
    grid, filt = build(make, (11, 12, 13), apply_precision(precision))
    # The coefficients sum to 1 exactly; only the products a_n * 3.7 are rounded.
    f = jnp.full(grid.n, 3.7, dtype=grid.dtype)
    eps = np.finfo(grid.dtype).eps
    for axis in range(3):
        np.testing.assert_allclose(
            np.asarray(filt(f, axis)), np.asarray(f), rtol=4 * eps, atol=0
        )
    one = jnp.ones(grid.n, dtype=grid.dtype)  # exact: all products are exact
    np.testing.assert_array_equal(np.asarray(filt(one, 0)), np.asarray(one))


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_grid_scale_oscillation_removed(precision, name, order, make, axis):
    grid, filt = build(make, (12, 14, 16), apply_precision(precision))
    i = jnp.arange(grid.n[axis])
    shape = [1, 1, 1]
    shape[axis] = grid.n[axis]
    f = jnp.broadcast_to(((-1.0) ** i).reshape(shape), grid.n).astype(grid.dtype)
    eps = np.finfo(grid.dtype).eps
    assert float(jnp.max(jnp.abs(filt(f, axis)))) < 10 * eps


@pytest.mark.requires_x64
@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("m", [1, 3, 6, 10])
def test_transfer_function(name, order, make, m):
    # A Fourier mode sin(2π m x / L) is scaled by T(ω) = Σ a_n cos(n ω),
    # ω = 2π m / n, the transfer function of the filter at alpha = 0.
    grid, filt = build(make, (24, 11, 11), np.float64)
    x = mesh(grid)[0]
    f = jnp.sin(2 * math.pi * m * x)
    omega = 2 * math.pi * m / grid.n[0]
    a = filter_coefficients(order)
    transfer = sum(c * math.cos(n * omega) for n, c in enumerate(a))
    np.testing.assert_allclose(
        np.asarray(filt(f, 0)), transfer * np.asarray(f), rtol=0, atol=1e-13
    )


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matches_reference(precision, name, order, make, axis):
    # Random data against a0 f_i + Σ (a_n / 2)(f_{i+n} + f_{i-n}) built with np.roll.
    dtype = apply_precision(precision)
    grid, filt = build(make, (11, 12, 13), dtype)
    f = np.random.default_rng(3).standard_normal(grid.n).astype(dtype)
    a = filter_coefficients(order)
    f64 = f.astype(np.float64)
    expected = a[0] * f64 + sum(
        c / 2 * (np.roll(f64, -n, axis) + np.roll(f64, n, axis))
        for n, c in enumerate(a[1:], start=1)
    )
    tolerance = 1e-6 if dtype == np.float32 else 1e-14
    np.testing.assert_allclose(
        np.asarray(filt(jnp.asarray(f), axis)), expected, rtol=0, atol=tolerance * 10
    )


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matches_cruna_evaluation_order(precision, name, order, make, axis):
    # CRUNA's filter_pen_core_o*, interior stencil (and the periodic wrap of the _c_p
    # files): q_tmp = a0*q + a1*(q(i+1) + q(i-1)) + a2*(...) + ... with a_n / 2 stored,
    # rebuilt here with NumPy term by term in the precision of the run. Outside jit
    # crunja evaluates in the same order, so the results agree exactly (under jit
    # the compiler may fuse operations; that is a few ulp).
    dtype = np.dtype(apply_precision(precision))
    grid, filt = build(make, (13, 14, 15), dtype)
    q = np.random.default_rng(9).standard_normal(grid.n).astype(dtype)
    a = filter_coefficients(order)
    c = [dtype.type(a[0])] + [dtype.type(an / 2) for an in a[1:]]
    expected = c[0] * q
    for n in range(1, len(c)):
        expected = expected + c[n] * (np.roll(q, -n, axis) + np.roll(q, n, axis))
    np.testing.assert_array_equal(np.asarray(filt(jnp.asarray(q), axis)), expected)


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_smallest_grid(name, order, make):
    # n = order + 1 points: every point is read once by the stencil of each point.
    n = order + 1
    grid, filt = build(
        make, (n, n, n), np.float64 if jax.config.jax_enable_x64 else np.float32
    )
    f = np.random.default_rng(10).standard_normal(grid.n).astype(grid.dtype)
    a = filter_coefficients(order)
    expected = a[0] * f + sum(
        c / 2 * (np.roll(f, -k, 0) + np.roll(f, k, 0)) for k, c in enumerate(a[1:], 1)
    )
    np.testing.assert_allclose(np.asarray(filt(jnp.asarray(f), 0)), expected, atol=1e-5)


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_keeps_shape_and_dtype(precision, name, order, make):
    grid, filt = build(make, (11, 12, 13), apply_precision(precision))
    f = jnp.sin(mesh(grid)[1])
    for axis in range(3):
        g = filt(f, axis)
        assert g.shape == grid.n and g.dtype == grid.dtype


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_is_registered(name, order, make):
    assert registry.get("filter", name) is make


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_alpha_zero_is_the_default_and_accepted(name, order, make):
    f = jnp.asarray(np.random.default_rng(4).standard_normal((11, 12, 13)), jnp.float32)
    results = [build(make, (11, 12, 13), options=o)[1](f, 1) for o in
               ({}, {"alpha": 0.0}, {"alpha": 0}, {"alpha": -0.0})]  # fmt: skip
    for g in results[1:]:
        np.testing.assert_array_equal(np.asarray(g), np.asarray(results[0]))


@pytest.mark.parametrize("alpha", [0.35, 0.49, -0.1, 1e-9])
def test_alpha_not_zero_is_refused(alpha):
    with pytest.raises(SettingsError, match=r"^filter\.alpha: .*alpha = 0"):
        build(make_explicit_filter_o6, (16, 16, 16), options={"alpha": alpha})


@pytest.mark.parametrize("alpha", [True, False, "0", None, float("nan"), [0.0]])
def test_alpha_must_be_a_number(alpha):
    with pytest.raises(SettingsError, match=r"^filter\.alpha: must be a number"):
        build(make_explicit_filter_o6, (16, 16, 16), options={"alpha": alpha})


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_grid_too_small_is_refused_when_built(name, order, make):
    with pytest.raises(SettingsError, match=f"along x3 .* at least {order + 1} "):
        build(make, (16, 16, order))
    build(make, (16, 16, order + 1))


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("inactive", [0, 1, 2])
def test_inactive_axis_is_not_filtered(name, order, make, inactive):
    n = [16, 16, 16]
    n[inactive] = 1
    grid, filt = build(make, tuple(n))
    f = jnp.asarray(np.random.default_rng(5).standard_normal(grid.n), jnp.float32)
    assert filt(f, inactive) is f


class CountingFill:
    """Edge-layer filler that records its calls and fills with a constant."""

    def __init__(self, value):
        self.calls = []
        self.value = value

    def __call__(self, f, axis, width):
        self.calls.append((axis, width))
        pad = [(0, 0)] * 3
        pad[axis] = (width, width)
        return jnp.pad(f, pad, constant_values=self.value)


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_reads_neighbours_from_the_edge_layer(name, order, make):
    # With a filler that pads with a constant, the first point sees that constant
    # on its left: filtered f_0 = Σ_{n>=1} (a_n / 2) · 5 for f = 0.
    grid = make_grid(Geometry((16, 11, 1), (0.0,) * 3, (1.0,) * 3), np.float32)
    fill = CountingFill(5.0)
    filt = make({}, grid, fill)
    f = jnp.zeros(grid.n, dtype=jnp.float32)
    g = np.asarray(filt(f, 0))
    a = filter_coefficients(order)
    w = order // 2
    np.testing.assert_allclose(g[0], 5.0 * sum(a[1:]) / 2, rtol=1e-6)
    np.testing.assert_allclose(g[-1], 5.0 * sum(a[1:]) / 2, rtol=1e-6)
    np.testing.assert_array_equal(g[w:-w], 0.0)
    assert fill.calls == [(0, w)]
    filt(f, 2)
    assert fill.calls == [(0, w)]  # no layer along the inactive axis


def test_several_axes_in_one_jit(precision):
    grid, filt = build(
        make_explicit_filter_o10, (11, 12, 13), apply_precision(precision)
    )
    f = jnp.asarray(np.random.default_rng(6).standard_normal(grid.n), grid.dtype)
    both = jax.jit(lambda f: filt(filt(filt(f, 0), 1), 2))(f)
    assert both.dtype == grid.dtype
    np.testing.assert_allclose(
        np.asarray(both), np.asarray(filt(filt(filt(f, 0), 1), 2)), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_transpose_is_the_filter(name, order, make):
    # With a periodic edge layer the filter is symmetric, so the backward (adjoint)
    # pass applies the same filter. (A filler with other boundaries would break this.)
    grid, filt = build(make, (11, 12, 13))
    g = jnp.asarray(np.random.default_rng(7).standard_normal(grid.n), jnp.float32)
    (back,) = jax.linear_transpose(lambda f: filt(f, 1), g)(g)
    np.testing.assert_allclose(
        np.asarray(back), np.asarray(filt(g, 1)), rtol=1e-6, atol=1e-6
    )


@pytest.mark.requires_x64
def test_gradient():
    grid, filt = build(make_explicit_filter_o6, (11, 12, 13), np.float64)
    f = jnp.asarray(np.random.default_rng(8).standard_normal(grid.n))
    jax.test_util.check_grads(
        lambda f: jnp.sum(filt(f, 0) ** 2 * filt(f, 2)), (f,), order=1, modes=["rev"]
    )


@pytest.mark.parametrize(
    ("axis", "shape", "match"),
    [
        (3, (11, 12, 13), "axis"),
        (True, (11, 12, 13), "axis"),
        (0, (12, 12, 13), "n = 11 along x1"),
        (0, (11, 12), "n = 11 along x1"),
    ],
)
def test_refuses_invalid_arguments(axis, shape, match):
    _, filt = build(make_explicit_filter_o2, (11, 12, 13))
    with pytest.raises(ValueError, match=match) as err:
        filt(jnp.zeros(shape, dtype=jnp.float32), axis)
    assert type(err.value) is ValueError
