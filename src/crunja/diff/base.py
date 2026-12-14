"""The type of a derivative operator."""

from collections.abc import Callable

import jax

__all__ = ["Diff"]

type Diff = Callable[[jax.Array, int], jax.Array]
"""Derivative operator ``(f, axis)`` -> ``df/dx`` along ``axis``, with the shape and
type of ``f``; made from a grid and an edge-layer filler by a ``diff`` block.

A ``diff`` block may carry the attribute ``max_modified_wavenumber``, the largest
modified wavenumber of its stencil times ``dx`` (the eigenvalues of the discrete
derivative are at most this value divided by ``dx``); the CFL check before a run
reads it and only reports the CFL number if it is missing."""
