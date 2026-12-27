"""Checks of numbers, shared by the modules of crunja.

Each returns the value as Python numbers, or None if it does not hold such numbers;
the caller raises the error, since it knows which entry the value belongs to. NumPy
numbers count, ``bool`` does not.
"""

import math
import numbers
import operator
from collections.abc import Callable
from typing import Any

import numpy as np


def as_integer(value: object) -> int | None:
    """Return ``value`` as a Python integer, or None if it is no integer.

    An array with no axes that holds an integer counts, unless JAX knows its value only
    during the run.
    """
    if isinstance(value, bool | np.bool_):
        return None
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        return None


def as_float(value: object) -> float | None:
    """Return ``value`` as a Python float, or None if it is no finite number.

    An integer beyond the range of a float is refused, and so is every array.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def triple[T](
    value: Any, convert: Callable[[object], T | None]
) -> tuple[T, T, T] | None:
    """Return the three entries of ``value``, converted by one of the functions above.

    None if ``value`` does not have three entries or one of them is refused.
    """
    try:
        entries = [convert(v) for v in value]
    except TypeError:  # nothing one can loop over, such as a single number
        return None
    if len(entries) != 3:
        return None
    a, b, c = entries
    if a is None or b is None or c is None:
        return None
    return (a, b, c)
