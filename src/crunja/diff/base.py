"""The type of a derivative operator."""

from collections.abc import Callable

import jax

__all__ = ["Diff"]

type Diff = Callable[[jax.Array, int], jax.Array]
"""Derivative operator ``(f, axis)`` -> ``df/dx`` along ``axis``, with the shape and
type of ``f``; made from a grid and an edge-layer filler by a ``diff`` block."""
