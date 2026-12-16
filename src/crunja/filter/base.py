"""The type of a spatial filter."""

from collections.abc import Callable

import jax

__all__ = ["Filter"]

type Filter = Callable[[jax.Array, int], jax.Array]
"""Filter ``(f, axis)`` -> ``f`` filtered along ``axis``, with the shape and type of
``f``; made from its options, a grid and an edge-layer filler by a ``filter``
block. The block reads its options with ``options[key]`` or
``options.get(key, default)``, which also stores the value with the run."""
