"""Explicit central differences of order 2, 4 and 6 on a periodic grid.

The first derivative at point ``i`` along an axis with spacing ``dx`` is

    df_i = Σ_k c_k (f_{i+k} - f_{i-k}) / dx,   k = 1, ..., order / 2,

with the standard coefficients ``c_k`` [1]_, [2]_. The stencil uses integer weights
and one division, for order 6 ``(45 d_1 - 9 d_2 + d_3) / (60 dx)`` with
``d_k = f_{i+k} - f_{i-k}``; the differences are formed first, so the result is exactly
zero for a constant field. The neighbours beyond the ends of the axis come from the
edge layer. Along an inactive axis (one grid point) the derivative is zero.

Compared with CRUNA: the stencils are its ``diff_x*_core_o2_e_c_p`` and
``diff_pen_core_o{4,6}_e_c_p``, with the same integer weights. The results are equal
mathematically, not bit for bit, because of the differences formed first. Along an axis
with one point CRUNA uses an empty stencil, which also gives zero.

References
----------
.. [1] A. Hölter, S. Weinzierl and M. Lemke, "Finite difference time domain
   discretization for room acoustic simulation based on the non-linear Euler
   equations", Acta Acustica 8, 75 (2024), https://doi.org/10.1051/aacus/2024071.
   Appendix, eqs. (A1) to (A3).
.. [2] S. K. Lele, "Compact finite difference schemes with spectral-like
   resolution", Journal of Computational Physics 103, 16-42 (1992),
   https://doi.org/10.1016/0021-9991(92)90324-R. Eq. (2.1) with the constraints
   (2.1.1) to (2.1.3); the explicit central differences are its members without
   derivatives of the neighbouring points (alpha = beta = 0).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from crunja.diff.base import Diff
from crunja.geometry import Grid
from crunja.parallelism import FillEdge, check_axis, check_width
from crunja.registry import register

__all__ = ["central_coefficients", "make_diff_o2", "make_diff_o4", "make_diff_o6"]

# order -> (integer weights of d_1 .. d_w, common denominator);
# Hölter et al. (2024), eqs. (A1) to (A3)
_WEIGHTS: dict[int, tuple[tuple[int, ...], int]] = {
    2: ((1,), 2),
    4: ((8, -1), 12),
    6: ((45, -9, 1), 60),
}


def _weights(order: int) -> tuple[tuple[int, ...], int]:
    if not isinstance(order, int) or order not in _WEIGHTS:  # refuses 6.0, equal to 6
        raise ValueError(f"order must be 2, 4 or 6, not {order!r}")
    return _WEIGHTS[order]


def central_coefficients(order: int) -> tuple[float, ...]:
    """Return the coefficients of the explicit central first derivative.

    Parameters
    ----------
    order : int
        Order of accuracy: 2, 4 or 6.

    Returns
    -------
    tuple of float
        ``c_1, ..., c_w`` with ``w = order // 2``, such that
        ``df_i ≈ Σ_k c_k (f_{i+k} - f_{i-k}) / dx``: ``(1/2,)``,
        ``(2/3, -1/12)`` and ``(3/4, -3/20, 1/60)``.

    Raises
    ------
    ValueError
        If ``order`` is not 2, 4 or 6.
    """
    weights, denominator = _weights(order)
    return tuple(w / denominator for w in weights)


def _max_modified_wavenumber(order: int) -> float:
    """Return the largest modified wavenumber of the stencil, times ``dx``.

    A wave ``exp(i k x)`` is differentiated to ``i κ(k dx) / dx`` times itself, with
    ``κ(θ) = 2 Σ_k c_k sin(k θ)``; this is the maximum of ``κ`` over ``θ`` in
    ``[0, π]``. It bounds the eigenvalues of the discrete derivative, ``κ_max / dx``,
    and with them the stable time step.
    """
    c = central_coefficients(order)
    # The maximum lies where κ'(θ) = 2 Σ_k k c_k cos(k θ) = 0. With x = cos θ, cos(k θ)
    # is the Chebyshev polynomial T_k(x), so the candidates are the roots x of
    # Σ_k k c_k T_k(x); the factor 2 does not move them.
    series = np.polynomial.chebyshev.Chebyshev(
        [0.0, *(k * ck for k, ck in enumerate(c, 1))]
    )
    roots = [x.real for x in series.roots() if abs(x.imag) < 1e-12 and abs(x.real) <= 1]
    return max(
        2 * sum(ck * math.sin(k * math.acos(x)) for k, ck in enumerate(c, 1))
        for x in roots
    )


def _make_diff(order: int, grid: Grid, fill_edge: FillEdge) -> Diff:
    weights, denominator = _weights(order)
    width = len(weights)
    check_width(grid, width)

    def diff(f: jax.Array, axis: int) -> jax.Array:
        a = check_axis(grid, f, axis)
        n = grid.n[a]
        if not grid.active[a]:
            return jnp.zeros_like(f)
        # g is f with `width` more points on each side: point i of f is g[width + i].
        g = fill_edge(f, a, width)
        # The loop runs over the stencil weights, not over the grid points: each
        # slice holds the neighbour at distance k of all n points at once.
        total = jnp.zeros_like(f)
        for k, w in enumerate(weights, start=1):
            ahead = lax.slice_in_dim(g, width + k, width + k + n, axis=a)  # f[i + k]
            behind = lax.slice_in_dim(g, width - k, width - k + n, axis=a)  # f[i - k]
            total = total + w * (ahead - behind)
        return total / (denominator * grid.dx[a])

    return diff


def _docstring(order: int) -> str:
    kappa = _max_modified_wavenumber(order)
    return f"""Make the explicit central derivative of order {order}.

    Parameters
    ----------
    grid : Grid
        The grid; each operator uses the spacing of its own axis.
    fill_edge : FillEdge
        Edge-layer filler of the ``parallelism`` block.

    Returns
    -------
    Diff
        ``diff(f, axis)``: the derivative of ``f`` along ``axis`` (0, 1 or 2 for
        ``x1``, ``x2``, ``x3``), with the shape and type of ``f``; zero along an
        inactive axis.

    Raises
    ------
    SettingsError
        If an active axis has fewer than {order + 1} grid points.
    ValueError
        From ``diff``, if ``axis`` is not 0, 1 or 2, or ``f`` does not have three
        axes with ``grid.n[axis]`` points along ``axis``.

    Notes
    -----
    The attribute ``max_modified_wavenumber`` of this function is the largest
    modified wavenumber of the stencil times ``dx``, {kappa:.5f}; the CFL check before
    a run reads it.
    """


@register("diff", "explicit_central_o2")
def make_diff_o2(grid: Grid, fill_edge: FillEdge) -> Diff:  # noqa: D103
    return _make_diff(2, grid, fill_edge)


@register("diff", "explicit_central_o4")
def make_diff_o4(grid: Grid, fill_edge: FillEdge) -> Diff:  # noqa: D103
    return _make_diff(4, grid, fill_edge)


@register("diff", "explicit_central_o6")
def make_diff_o6(grid: Grid, fill_edge: FillEdge) -> Diff:  # noqa: D103
    return _make_diff(6, grid, fill_edge)


# The three functions differ only in the order, so their docstrings are made here.
for _order, _make in ((2, make_diff_o2), (4, make_diff_o4), (6, make_diff_o6)):
    _make.__doc__ = _docstring(_order)
    _make.max_modified_wavenumber = _max_modified_wavenumber(_order)  # type: ignore[attr-defined]
del _order, _make
