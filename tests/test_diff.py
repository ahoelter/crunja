import math

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from crunja import registry
from crunja.diff import central_coefficients
from crunja.diff.explicit_central import make_diff_o2, make_diff_o4, make_diff_o6
from crunja.geometry import coordinates, make_grid
from crunja.parallelism.single import make_fill_edge
from crunja.settings import Geometry, SettingsError, apply_precision

ORDERS = [
    ("explicit_central_o2", 2, make_diff_o2),
    ("explicit_central_o4", 4, make_diff_o4),
    ("explicit_central_o6", 6, make_diff_o6),
]


def build(make, n, dtype=np.float32, x_min=(0.0, 0.0, 0.0), x_max=(1.0, 1.0, 1.0)):
    grid = make_grid(Geometry(n, x_min, x_max), dtype)
    return grid, make(grid, make_fill_edge(grid))


def mesh(grid):
    """Coordinates of every grid point, each of shape ``grid.n``."""
    return jnp.meshgrid(*coordinates(grid), indexing="ij")


@pytest.mark.requires_x64
@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_accuracy_order(name, order, make, axis):
    # sin(2π x / L) along `axis` on a box of length 2 there, 8 points elsewhere.
    errors = []
    for n_axis in (16, 32):
        n = [8, 8, 8]
        n[axis] = n_axis
        x_max = [1.0, 1.0, 1.0]
        x_max[axis] = 2.0
        grid, diff = build(make, tuple(n), np.float64, x_max=tuple(x_max))
        x = mesh(grid)[axis]
        k = 2 * math.pi / 2.0
        error = diff(jnp.sin(k * x), axis) - k * jnp.cos(k * x)
        errors.append(float(jnp.max(jnp.abs(error))))
    assert order - 0.3 < math.log2(errors[0] / errors[1]) < order + 0.3


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_constant_has_zero_derivative(precision, name, order, make):
    grid, diff = build(make, (8, 9, 10), apply_precision(precision))
    f = jnp.full(grid.n, 3.7, dtype=grid.dtype)
    for axis in range(3):
        assert not np.asarray(diff(f, axis)).any()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_uses_spacing_of_its_own_axis(precision, axis):
    # Detects a spacing of the wrong axis (an error of 50 % or more); the order of
    # accuracy is checked in test_accuracy_order and test_matches_reference.
    grid, diff = build(make_diff_o6, (16, 24, 32), apply_precision(precision))
    x = mesh(grid)[axis]
    exact = 2 * math.pi * jnp.cos(2 * math.pi * x)
    error = jnp.max(jnp.abs(diff(jnp.sin(2 * math.pi * x), axis) - exact))
    assert float(error) < 1e-3 * 2 * math.pi


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_keeps_shape_and_dtype(precision, name, order, make):
    grid, diff = build(make, (8, 9, 10), apply_precision(precision))
    f = jnp.sin(mesh(grid)[1])
    for axis in range(3):
        df = diff(f, axis)
        assert df.shape == grid.n and df.dtype == grid.dtype


def test_coefficients():
    assert central_coefficients(2) == (1 / 2,)
    assert central_coefficients(4) == (2 / 3, -1 / 12)
    assert central_coefficients(6) == (3 / 4, -3 / 20, 1 / 60)


@pytest.mark.parametrize("order", [2, 4, 6])
def test_coefficients_are_consistent(order):
    # A first derivative of a linear function is exact: 2 Σ k c_k = 1.
    c = central_coefficients(order)
    assert 2 * sum(k * ck for k, ck in enumerate(c, start=1)) == pytest.approx(1.0)


@pytest.mark.parametrize("order", [8, 0, 3, -2, 6.0, True, "6"])
def test_unknown_order(order):
    with pytest.raises(ValueError, match="order"):
        central_coefficients(order)


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_is_registered(name, order, make):
    assert registry.get("diff", name) is make


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_grid_too_small_is_refused_when_built(name, order, make):
    with pytest.raises(SettingsError, match=f"along x3 .* at least {order + 1} "):
        build(make, (16, 16, order))
    build(make, (16, 16, order + 1))


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("inactive", [0, 1, 2])
def test_inactive_axis_has_zero_derivative(name, order, make, inactive):
    # The field on a grid with one point along `inactive` equals one plane of the
    # same field on a grid with 8 points there, which is constant along it.
    dtype = np.float32
    n2, n3 = [16, 16, 16], [16, 16, 16]
    n2[inactive], n3[inactive] = 1, 8
    grid2, diff2 = build(make, tuple(n2), dtype)
    grid3, diff3 = build(make, tuple(n3), dtype)
    a, b = (axis for axis in range(3) if axis != inactive)
    x = mesh(grid3)
    f3 = jnp.sin(2 * math.pi * x[a]) * jnp.cos(4 * math.pi * x[b])
    plane = [slice(None)] * 3
    plane[inactive] = slice(0, 1)
    f2 = f3[tuple(plane)]
    zero = diff2(f2, inactive)
    assert zero.shape == f2.shape and zero.dtype == dtype
    assert not np.asarray(zero).any()
    for axis in (a, b):
        np.testing.assert_array_equal(
            np.asarray(diff2(f2, axis)), np.asarray(diff3(f3, axis)[tuple(plane)])
        )


def test_zero_derivative_keeps_dtype(precision):
    grid, diff = build(make_diff_o6, (8, 9, 1), apply_precision(precision))
    zero = diff(jnp.ones(grid.n, dtype=grid.dtype), 2)
    assert zero.shape == grid.n and zero.dtype == grid.dtype


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_one_dimensional_grid(name, order, make):
    grid, diff = build(make, (16, 1, 1))
    f = jnp.sin(2 * math.pi * mesh(grid)[0])
    assert not np.asarray(diff(f, 1)).any() and not np.asarray(diff(f, 2)).any()
    exact = 2 * math.pi * jnp.cos(2 * math.pi * mesh(grid)[0])
    assert float(jnp.max(jnp.abs(diff(f, 0) - exact))) < 0.2 * 2 * math.pi


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matches_reference(precision, name, order, make, axis):
    # Random data against Σ_k c_k (f[i+k] - f[i-k]) / dx built with np.roll in double.
    dtype = apply_precision(precision)
    grid, diff = build(make, (9, 11, 13), dtype, x_max=(1.0, 2.0, 3.0))
    f = np.random.default_rng(1).standard_normal(grid.n).astype(dtype)
    expected = (
        sum(
            c * (np.roll(f, -k, axis) - np.roll(f, k, axis)).astype(np.float64)
            for k, c in enumerate(central_coefficients(order), start=1)
        )
        / grid.dx[axis]
    )
    tolerance = 1e-5 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(
        np.asarray(diff(jnp.asarray(f), axis)), expected, rtol=0, atol=tolerance * 30
    )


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
    # With a filler that pads with a constant, the end points see that constant
    # instead of the periodic neighbours: the stencil uses the layer, not a roll.
    grid = make_grid(Geometry((8, 9, 1), (0.0,) * 3, (1.0,) * 3), np.float32)
    fill = CountingFill(5.0)
    diff = make(grid, fill)
    f = jnp.zeros(grid.n, dtype=jnp.float32)
    df = np.asarray(diff(f, 0))
    w = order // 2
    weights = central_coefficients(order)
    dx = grid.dx[0]
    # first point: only f[-k] lies in the layer, so df = -Σ c_k * 5 / dx; last: +.
    np.testing.assert_allclose(df[0], -5.0 * sum(weights) / dx, rtol=1e-6)
    np.testing.assert_allclose(df[-1], 5.0 * sum(weights) / dx, rtol=1e-6)
    np.testing.assert_array_equal(df[w:-w], 0.0)
    assert fill.calls == [(0, w)]
    diff(f, 2)
    assert fill.calls == [(0, w)]  # no layer along the inactive axis


def test_several_axes_in_one_jit(precision):
    grid, diff = build(make_diff_o6, (8, 9, 10), apply_precision(precision))
    x1, x2, x3 = mesh(grid)
    f = jnp.sin(2 * math.pi * x1) + jnp.cos(2 * math.pi * x2) * jnp.sin(
        2 * math.pi * x3
    )
    total = jax.jit(lambda f: diff(f, 0) + diff(f, 1) + diff(f, 2))(f)
    assert total.dtype == grid.dtype
    np.testing.assert_allclose(
        np.asarray(total),
        np.asarray(diff(f, 0) + diff(f, 1) + diff(f, 2)),
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.requires_x64
@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
def test_gradient(name, order, make):
    grid, diff = build(make, (8, 9, 10), np.float64)
    f = jnp.asarray(np.random.default_rng(2).standard_normal(grid.n))
    jax.test_util.check_grads(
        lambda f: jnp.sum(diff(f, 0) ** 2 + diff(f, 1) * diff(f, 2)),
        (f,),
        order=1,
        modes=["rev"],
    )


def test_works_under_jit(precision):
    grid, diff = build(make_diff_o6, (8, 9, 10), apply_precision(precision))
    f = jnp.sin(2 * math.pi * mesh(grid)[2])
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda f: diff(f, 2))(f)),
        np.asarray(diff(f, 2)),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize(("name", "order", "make"), ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_transpose_is_the_negative_derivative(name, order, make, axis):
    # On a periodic grid the central difference is antisymmetric, so the backward
    # (adjoint) pass applies the same stencil with the opposite sign.
    grid, diff = build(make, (8, 9, 10), np.float32)
    g = jnp.asarray(np.random.default_rng(0).standard_normal(grid.n), jnp.float32)
    (back,) = jax.linear_transpose(lambda f: diff(f, axis), g)(g)
    np.testing.assert_allclose(
        np.asarray(back), -np.asarray(diff(g, axis)), rtol=1e-5, atol=1e-4
    )


@pytest.mark.parametrize(
    ("axis", "shape", "match"),
    [
        (3, (8, 9, 10), "axis"),
        (-1, (8, 9, 10), "axis"),
        (True, (8, 9, 10), "axis"),
        (1.0, (8, 9, 10), "axis"),
        (0, (9, 9, 10), "n = 8 along x1"),
        (0, (8, 9), "n = 8 along x1"),
    ],
)
def test_refuses_invalid_arguments(axis, shape, match):
    _, diff = build(make_diff_o2, (8, 9, 10))
    with pytest.raises(ValueError, match=match) as err:
        diff(jnp.zeros(shape, dtype=jnp.float32), axis)
    assert type(err.value) is ValueError


def test_accepts_numpy_integer_axis():
    grid, diff = build(make_diff_o2, (8, 9, 10))
    f = jnp.sin(2 * math.pi * mesh(grid)[1])
    np.testing.assert_array_equal(
        np.asarray(diff(f, np.int64(1))), np.asarray(diff(f, 1))
    )


def test_traced_axis_is_refused():
    _, diff = build(make_diff_o2, (8, 9, 10))
    with pytest.raises(ValueError, match="axis"):
        jax.jit(lambda f, a: diff(f, a))(jnp.zeros((8, 9, 10)), 1)


def test_refuses_wrong_shape_on_an_inactive_axis():
    _, diff = build(make_diff_o2, (8, 9, 1))
    with pytest.raises(ValueError, match="n = 1 along x3"):
        diff(jnp.zeros((8, 9, 2), dtype=jnp.float32), 2)
