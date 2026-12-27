import dataclasses
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crunja.geometry import Grid, coordinates, make_grid
from crunja.settings import Geometry, apply_precision

UNIT_CUBE = Geometry(n=(16, 8, 4), x_min=(0.0, 0.0, 0.0), x_max=(1.0, 1.0, 1.0))


def test_dx_excludes_the_end_point():
    grid = make_grid(UNIT_CUBE, np.dtype(np.float32))
    assert grid.dx == (1 / 16, 1 / 8, 1 / 4)
    assert (grid.n, grid.x_min, grid.x_max) == (
        UNIT_CUBE.n,
        UNIT_CUBE.x_min,
        UNIT_CUBE.x_max,
    )


def test_dx_of_a_shifted_box():
    geometry = Geometry(n=(10, 20, 5), x_min=(-1.0, 2.0, 0.5), x_max=(1.0, 3.0, 3.0))
    assert make_grid(geometry, np.dtype(np.float32)).dx == pytest.approx(
        (0.2, 0.05, 0.5)
    )


def test_coordinates(precision):
    dtype = apply_precision(precision)
    # 0.07 and 0.2 are not exact in binary: rounding once must give x_min + i * dx.
    geometry = Geometry(n=(10, 7, 1), x_min=(0.1, -0.3, 2.0), x_max=(0.8, 1.1, 3.0))
    grid = make_grid(geometry, dtype)
    xs = coordinates(grid)
    assert [x.shape for x in xs] == [(10,), (7,), (1,)]
    assert all(x.dtype == dtype for x in xs)
    for x, x_min, x_max, dx in zip(xs, grid.x_min, grid.x_max, grid.dx, strict=True):
        expected = (x_min + np.arange(x.shape[0]) * dx).astype(dtype)
        np.testing.assert_array_equal(np.asarray(x), expected)
        assert x[0] == x_min
        assert float(x[-1]) == pytest.approx(x_max - dx) and float(x[-1]) < x_max


def test_grid_takes_the_dtype(precision):
    dtype = apply_precision(precision)
    assert make_grid(UNIT_CUBE, dtype).dtype == dtype


def test_grid_dtype_is_normalised():
    dtype = make_grid(UNIT_CUBE, "float32").dtype
    assert isinstance(dtype, np.dtype) and dtype == np.float32


@pytest.mark.parametrize("dtype", [np.int32, np.float16, np.complex64, "int64", None])
def test_make_grid_refuses_other_types(dtype):
    with pytest.raises(ValueError, match="float32 or float64"):
        make_grid(UNIT_CUBE, dtype)
    with pytest.raises(ValueError, match="float32 or float64"):
        Grid(UNIT_CUBE.n, UNIT_CUBE.x_min, UNIT_CUBE.x_max, dtype)


def test_make_grid_refuses_double_without_the_64_bit_switch():
    code = (
        "import numpy as np; from crunja.geometry import make_grid; "
        "from crunja.settings import Geometry; "
        "make_grid(Geometry((4, 4, 4), (0.0,) * 3, (1.0,) * 3), np.dtype(np.float64))"
    )
    env = {**os.environ, "JAX_ENABLE_X64": "0"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode != 0
    assert "ValueError" in out.stderr and "apply_precision" in out.stderr


def test_grid_is_hashable_and_a_static_jit_argument():
    grid = make_grid(UNIT_CUBE, np.dtype(np.float32))
    assert hash(grid) == hash(make_grid(UNIT_CUBE, np.dtype(np.float32)))

    def total(grid: Grid) -> jax.Array:
        return jnp.zeros(grid.n, grid.dtype).sum()

    assert jax.jit(total, static_argnums=0)(grid) == 0


def test_equal_grids_share_one_compilation():
    traces = []

    def total(grid: Grid) -> jax.Array:
        traces.append(grid)
        return jnp.zeros(grid.n, grid.dtype).sum()

    compiled = jax.jit(total, static_argnums=0)
    compiled(make_grid(UNIT_CUBE, np.float32))
    compiled(make_grid(UNIT_CUBE, "float32"))
    compiled(Grid([16, 8, 4], [0, 0, 0], [1, 1, 1], np.float32))
    assert len(traces) == 1
    compiled(
        make_grid(Geometry((8, 8, 4), UNIT_CUBE.x_min, UNIT_CUBE.x_max), np.float32)
    )
    assert len(traces) == 2


def test_grid_made_directly_is_normalised():
    grid = Grid(np.array([16, 8, 4]), [0, 0, 0], (1, 1.0, np.float32(1)), np.float32)
    assert grid == make_grid(UNIT_CUBE, np.float32)
    assert hash(grid) == hash(make_grid(UNIT_CUBE, np.float32))
    assert type(grid.n[0]) is int and type(grid.x_max[2]) is float
    assert isinstance(grid.dtype, np.dtype) and grid.dx == (1 / 16, 1 / 8, 1 / 4)


@pytest.mark.parametrize(
    ("n", "x_min", "x_max", "match"),
    [
        ((16, 8, 0), (0, 0, 0), (1, 1, 1), "grid n"),
        ((16, 8, 4.0), (0, 0, 0), (1, 1, 1), "grid n"),
        ((16, 8, True), (0, 0, 0), (1, 1, 1), "grid n"),
        ((16, 8), (0, 0, 0), (1, 1, 1), "grid n"),
        (16, (0, 0, 0), (1, 1, 1), "grid n"),
        ((16, 8, 4), (0, 0, float("nan")), (1, 1, 1), "grid x_min"),
        ((16, 8, 4), (0, 0, 0), (1, "1", 1), "grid x_max"),
        ((16, 8, 4), (0, 0, 0), (1, 0, 1), "greater than x_min"),
    ],
)
def test_grid_refuses_invalid_entries(n, x_min, x_max, match):
    with pytest.raises(ValueError, match=match):
        Grid(n, x_min, x_max, np.dtype(np.float32))


def test_grid_refuses_a_number_beyond_the_range_of_a_float():
    with pytest.raises(ValueError, match="grid x_max"):
        Grid((16, 8, 4), (0, 0, 0), (1, 10**400, 1), np.dtype(np.float32))


def test_grid_error_names_the_direction():
    with pytest.raises(ValueError, match=r"greater than x_min in x2: 0\.0 <= 0\.0$"):
        Grid((16, 8, 4), (0, 0, 0), (1, 0, 1), np.dtype(np.float32))


@pytest.mark.parametrize(
    ("n", "active"),
    [
        ((16, 8, 4), (True, True, True)),
        ((16, 8, 1), (True, True, False)),
        ((1, 8, 1), (False, True, False)),
        ((1, 1, 1), (False, False, False)),
    ],
)
def test_active_axes_have_more_than_one_point(n, active):
    grid = Grid(n, UNIT_CUBE.x_min, UNIT_CUBE.x_max, np.float32)
    assert grid.active == active and all(type(a) is bool for a in grid.active)


def test_active_is_not_a_field():
    # Derived from n, so equality, hash and the constructor stay as they are.
    grid = make_grid(UNIT_CUBE, np.float32)
    assert "active" not in {f.name for f in dataclasses.fields(grid)}
    assert hash(grid) == hash(make_grid(UNIT_CUBE, np.float32))


def test_active_selects_code_under_jit():
    def shift(grid: Grid, f: jax.Array) -> jax.Array:
        return f + 1 if grid.active[2] else f - 1

    compiled = jax.jit(shift, static_argnums=0)
    f = jnp.zeros(())
    assert compiled(make_grid(UNIT_CUBE, np.float32), f) == 1
    flat = Geometry((16, 8, 1), UNIT_CUBE.x_min, UNIT_CUBE.x_max)
    assert compiled(make_grid(flat, np.float32), f) == -1


def test_coordinates_inside_jit(precision):
    grid = make_grid(UNIT_CUBE, apply_precision(precision))
    xs = jax.jit(lambda: coordinates(grid))()
    assert all(x.dtype == grid.dtype for x in xs)
    np.testing.assert_array_equal(np.asarray(xs[0]), np.asarray(coordinates(grid)[0]))
