import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crunja import registry
from crunja.geometry import make_grid
from crunja.parallelism import check_width
from crunja.parallelism.single import make_fill_edge
from crunja.settings import Geometry, SettingsError, apply_precision


def grid_of(n, dtype=np.float32):
    return make_grid(Geometry(n, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), dtype)


def periodic_extension(f, axis, width):
    """Reference: index ``-width .. n + width - 1`` taken modulo ``n``."""
    n = f.shape[axis]
    return np.take(f, np.arange(-width, n + width) % n, axis=axis)


def test_wraps_along_axis_0(precision):
    dtype = apply_precision(precision)
    fill = make_fill_edge(grid_of((5, 4, 3), dtype))
    f = jnp.arange(5 * 4 * 3, dtype=dtype).reshape(5, 4, 3)
    g = fill(f, 0, 2)
    assert g.shape == (9, 4, 3) and g.dtype == f.dtype
    assert jnp.array_equal(g[:2], f[-2:]) and jnp.array_equal(g[-2:], f[:2])
    assert jnp.array_equal(g[2:-2], f)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("width", [0, 1, 2, 3])
def test_wraps_along_each_axis(precision, axis, width):
    dtype = apply_precision(precision)
    fill = make_fill_edge(grid_of((5, 4, 3), dtype))
    f = jnp.arange(5 * 4 * 3, dtype=dtype).reshape(5, 4, 3)
    g = fill(f, axis, width)
    assert g.dtype == f.dtype
    np.testing.assert_array_equal(
        np.asarray(g), periodic_extension(np.asarray(f), axis, width)
    )


def test_layers_of_two_axes_fill_the_corners():
    fill = make_fill_edge(grid_of((5, 4, 3)))
    f = jnp.arange(5 * 4 * 3, dtype=jnp.float32).reshape(5, 4, 3)
    g = fill(fill(f, 0, 2), 1, 1)
    expected = periodic_extension(periodic_extension(np.asarray(f), 0, 2), 1, 1)
    assert g.shape == (9, 6, 3)
    np.testing.assert_array_equal(np.asarray(g), expected)


def test_works_under_jit(precision):
    dtype = apply_precision(precision)
    fill = make_fill_edge(grid_of((6, 5, 4), dtype))
    f = jnp.arange(6 * 5 * 4, dtype=dtype).reshape(6, 5, 4)
    g = jax.jit(lambda f: fill(f, 1, 2))(f)
    assert g.dtype == dtype
    np.testing.assert_array_equal(np.asarray(g), np.asarray(fill(f, 1, 2)))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_transpose_adds_the_layers_back(precision, axis):
    # The transpose of the filler adds each layer point back onto its source point.
    dtype = apply_precision(precision)
    fill = make_fill_edge(grid_of((5, 6, 7), dtype))
    f = jnp.zeros((5, 6, 7), dtype=dtype)
    g = jnp.arange(np.prod(fill(f, axis, 2).shape), dtype=dtype)
    g = g.reshape(fill(f, axis, 2).shape)
    (back,) = jax.linear_transpose(lambda f: fill(f, axis, 2), f)(g)
    n = f.shape[axis]
    expected = np.zeros(f.shape, dtype=dtype)
    for i, source in enumerate(np.arange(-2, n + 2) % n):
        index = [slice(None)] * 3
        index[axis] = source
        expected[tuple(index)] += np.take(np.asarray(g), i, axis=axis)
    assert back.dtype == dtype
    np.testing.assert_array_equal(np.asarray(back), expected)


def test_accepts_numpy_integers():
    grid = grid_of((5, 4, 3))
    f = jnp.arange(5 * 4 * 3, dtype=jnp.float32).reshape(5, 4, 3)
    g = make_fill_edge(grid)(f, np.int64(1), np.int32(2))
    np.testing.assert_array_equal(
        np.asarray(g), periodic_extension(np.asarray(f), 1, 2)
    )
    check_width(grid, np.int64(1))


def test_invalid_arguments_fail_when_traced():
    fill = make_fill_edge(grid_of((5, 4, 3)))
    f = jnp.zeros((5, 4, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match="from 0 to 5, not 6"):
        jax.jit(lambda f: fill(f, 0, 6))(f)
    with pytest.raises(ValueError, match="width"):
        jax.jit(lambda f, w: fill(f, 0, w))(f, 2)


def test_minimum_grid_passes_check_and_fill():
    grid = grid_of((7, 7, 7))
    check_width(grid, 3)
    g = make_fill_edge(grid)(jnp.zeros((7, 7, 7), dtype=jnp.float32), 2, 3)
    assert g.shape == (7, 7, 13)


def test_is_registered_as_single():
    assert registry.get("parallelism", "single") is make_fill_edge


@pytest.mark.parametrize(
    ("axis", "width", "shape", "match"),
    [
        (3, 1, (5, 4, 3), "axis"),
        (-1, 1, (5, 4, 3), "axis"),
        (True, 1, (5, 4, 3), "axis"),
        (1.0, 1, (5, 4, 3), "axis"),
        (0, -1, (5, 4, 3), "width"),
        (0, 1.0, (5, 4, 3), "width"),
        (0, True, (5, 4, 3), "width"),
        (2, 4, (5, 4, 3), "from 0 to 3, not 4"),
        (0, 1, (4, 4, 3), "5 points"),
        (0, 1, (5, 4), "shape"),
        (0, 1, (5, 4, 3, 2), "shape"),
    ],
)
def test_fill_refuses_invalid_arguments(axis, width, shape, match):
    fill = make_fill_edge(grid_of((5, 4, 3)))
    with pytest.raises(ValueError, match=match) as err:
        fill(jnp.zeros(shape, dtype=jnp.float32), axis, width)
    assert type(err.value) is ValueError


def test_grid_too_small_is_a_clear_error():
    with pytest.raises(
        SettingsError,
        match=r"^geometry\.n: 4 points along x3 are too few .* at least 7 are needed$",
    ):
        check_width(grid_of((16, 16, 4)), 3)


@pytest.mark.parametrize(
    ("n", "width", "axis"),
    [
        ((6, 16, 16), 3, 0),
        ((16, 4, 16), 2, 1),
        ((16, 16, 2), 1, 2),
        ((2, 1, 2), 1, 0),
        ((16, 1, 4), 3, 2),
        ((1, 4, 16), 3, 1),
    ],
)
def test_check_width_names_the_first_small_axis(n, width, axis):
    with pytest.raises(SettingsError, match=f"along x{axis + 1} ") as err:
        check_width(grid_of(n), width)
    message = str(err.value)
    assert f"{n[axis]} points" in message and f"width {width}" in message


@pytest.mark.parametrize(
    ("n", "width"), [((7, 7, 7), 3), ((5, 9, 5), 2), ((1, 1, 1), 0)]
)
def test_check_width_accepts_enough_points(n, width):
    check_width(grid_of(n), width)


@pytest.mark.parametrize(
    "n", [(16, 16, 1), (16, 1, 16), (1, 16, 16), (16, 1, 1), (1, 1, 1)]
)
def test_check_width_skips_inactive_axes(n):
    # An axis with one grid point has no stencil and no filter, so it needs no layer.
    check_width(grid_of(n), 3)


@pytest.mark.parametrize("width", [-1, 1.0, True, None])
def test_check_width_refuses_invalid_width(width):
    with pytest.raises(ValueError, match="width") as err:
        check_width(grid_of((16, 16, 16)), width)
    assert type(err.value) is ValueError  # a mistake in the code, not in the settings
