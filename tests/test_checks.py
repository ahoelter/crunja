"""The checks of single numbers that settings, grid and building blocks share."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crunja._checks import as_float, as_integer, triple


@pytest.mark.parametrize(
    "value", [3, np.int32(3), np.int64(3), np.array(3), jnp.asarray(3)]
)
def test_integers(value):
    assert as_integer(value) == 3 and type(as_integer(value)) is int


@pytest.mark.parametrize("value", [True, np.True_, 3.0, np.float64(3), "3", None, [3]])
def test_no_integers(value):
    assert as_integer(value) is None


@pytest.mark.parametrize("value", [2, 2.0, np.int32(2), np.float32(2), np.float64(2)])
def test_numbers(value):
    assert as_float(value) == 2.0 and type(as_float(value)) is float


@pytest.mark.parametrize(
    "value",
    [True, np.True_, "2", None, [2.0], math.nan, math.inf, 10**400, 2j, np.array(2.0)],
)
def test_no_finite_numbers(value):
    assert as_float(value) is None


def test_value_known_only_during_the_run_is_no_integer():
    found = []
    jax.jit(lambda n: found.append(as_integer(n)))(3)
    assert found == [None]


@pytest.mark.parametrize("value", [[1, 2, 3], (1, 2, 3), np.array([1, 2, 3])])
def test_three_entries(value):
    assert triple(value, as_integer) == (1, 2, 3)
    assert triple(value, as_float) == (1.0, 2.0, 3.0)
    assert type(triple(value, as_float)[2]) is float


@pytest.mark.parametrize(
    "value", [1, None, [], [1, 2], [1, 2, 3, 4], "123", np.ones((3, 3)), np.array(1)]
)
def test_not_three_entries(value):
    assert triple(value, as_float) is None


@pytest.mark.parametrize("position", [0, 1, 2])
def test_every_one_of_three_entries_is_checked(position):
    value = [1, 2, 3]
    value[position] = True
    assert triple(value, as_integer) is None
