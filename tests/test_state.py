import jax
import numpy as np
import pytest

from crunja.geometry import make_grid
from crunja.settings import Geometry, apply_precision
from crunja.state import FieldSpec, zeros_state

GEOMETRY = Geometry(n=(16, 8, 4), x_min=(0.0, 0.0, 0.0), x_max=(1.0, 1.0, 1.0))

FIELDS = (
    FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa"),
    FieldSpec("velocity_1", (0.0, 0.0, 0.0), "m/s"),
    FieldSpec("velocity_2", (0.0, 0.0, 0.0), "m/s"),
    FieldSpec("velocity_3", (0.0, 0.0, 0.0), "m/s"),
)


def test_zeros_state(precision):
    dtype = apply_precision(precision)
    grid = make_grid(GEOMETRY, dtype)
    state = zeros_state(grid, FIELDS)
    assert list(state) == [f.name for f in FIELDS]
    for array in state.values():
        assert array.shape == grid.n and array.dtype == dtype
        assert not np.asarray(array).any()


def test_state_is_a_pytree_with_one_leaf_per_field(precision):
    grid = make_grid(GEOMETRY, apply_precision(precision))
    fields = (FIELDS[3], FIELDS[0], FIELDS[2], FIELDS[1])  # not sorted by name
    state = zeros_state(grid, fields)
    assert len(jax.tree.leaves(state)) == len(fields)
    shifted = jax.jit(lambda s: jax.tree.map(lambda a: a + 0.5, s))(state)
    assert set(shifted) == {f.name for f in fields}
    assert all(a.dtype == grid.dtype for a in shifted.values())


def test_zeros_state_refuses_duplicate_names():
    grid = make_grid(GEOMETRY, np.dtype(np.float32))
    with pytest.raises(ValueError, match="more than once: pressure, velocity_1$"):
        zeros_state(grid, (*FIELDS, FIELDS[1], FIELDS[0], FIELDS[1]))


def test_zeros_state_without_fields():
    assert zeros_state(make_grid(GEOMETRY, np.dtype(np.float32)), ()) == {}


def test_field_spec_is_frozen_and_hashable():
    spec = FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa")
    assert hash(spec) == hash(FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa"))
    with pytest.raises(AttributeError):
        spec.name = "p"  # type: ignore[misc]


def test_field_spec_position_is_stored_as_floats():
    spec = FieldSpec("velocity_1", [0.5, 0, np.float32(0)], "m/s")
    assert spec.position == (0.5, 0.0, 0.0) and type(spec.position[1]) is float
    assert hash(spec) == hash(FieldSpec("velocity_1", (0.5, 0.0, 0.0), "m/s"))


@pytest.mark.parametrize(
    ("name", "position", "unit"),
    [
        ("", (0.0, 0.0, 0.0), "Pa"),
        (None, (0.0, 0.0, 0.0), "Pa"),
        ("pressure", (0.0, 0.0), "Pa"),
        ("pressure", (0.0, 1.0, 0.0), "Pa"),
        ("pressure", (-0.5, 0.0, 0.0), "Pa"),
        ("pressure", None, "Pa"),
        ("pressure", ("a", 0.0, 0.0), "Pa"),
        ("pressure", (0.0, 0.0, 0.0), None),
    ],
)
def test_field_spec_refuses_invalid_entries(name, position, unit):
    with pytest.raises(ValueError):
        FieldSpec(name, position, unit)


def test_field_spec_symbol_is_optional():
    assert FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa").symbol == ""
    spec = FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa", "p'")
    assert spec.symbol == "p'"
    assert spec != FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa")


def test_field_spec_refuses_a_unit_with_a_dollar():
    with pytest.raises(ValueError, match="unit"):
        FieldSpec("cost", (0.0, 0.0, 0.0), "$")


@pytest.mark.parametrize("symbol", [None, 1, "$p'$"])
def test_field_spec_refuses_invalid_symbol(symbol):
    with pytest.raises(ValueError, match="symbol"):
        FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa", symbol)
