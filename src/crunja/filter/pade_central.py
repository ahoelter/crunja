"""Padé-type central filters of Gaitonde and Visbal (2000) on a periodic grid.

The filtered values ``g`` of a field ``f`` along one axis satisfy [1]_, eq. (4),

    alpha g_{i-1} + g_i + alpha g_{i+1} = Σ_{n=0..N} (a_n / 2) (f_{i+n} + f_{i-n}),

with the coefficients ``a_n(alpha)`` of [1]_, Table 1, for the orders ``2N`` = 2, 4,
6, 8 and 10. At ``alpha = 0`` the left side is ``g_i`` alone, which gives the explicit
filter of the blocks ``explicit_central_o*``

    g_i = a_0 f_i + Σ_{n=1..N} (a_n / 2) (f_{i+n} + f_{i-n}).

The filter keeps constants and, for an even number of points, removes the odd-even
mode ``f_i = (-1)^i`` completely. All coefficients at ``alpha = 0`` are fractions with a
power of two as denominator, so they are exact in single and double precision. The
neighbours beyond the ends of the axis come from the edge layer. Along an inactive axis
(one grid point) the field is returned unchanged. The implicit filter (``alpha > 0``,
blocks ``implicit_central_o*``) is not implemented yet.

Compared with CRUNA: the formula is the interior stencil of its
``filter_pen_core_o*_i_c_o`` at ``filter.alpha = 0``, evaluated in the same order. In a
periodic direction it wraps around as ``filter_pen_core_o{2,6}_i_c_p``, which at
``alpha = 0`` reduce to this formula; CRUNA has no periodic filter of order 4, 8 or 10.
CRUNA's default is ``alpha = 0.35`` (an implicit filter), crunja's is 0, so a CRUNA
case without ``filter.alpha`` filters differently.

References
----------
.. [1] D. V. Gaitonde and M. R. Visbal, "Padé-type higher-order boundary filters
   for the Navier-Stokes equations", AIAA Journal 38, 2103-2112 (2000),
   https://doi.org/10.2514/2.872. Eq. (4) and Table 1.
"""

import math
from collections.abc import Callable, Mapping
from typing import Any

import jax
from jax import lax

from crunja.filter.base import Filter
from crunja.geometry import Grid
from crunja.parallelism import FillEdge, check_axis, check_width
from crunja.registry import register
from crunja.settings import SettingsError

__all__ = [
    "filter_coefficients",
    "make_explicit_filter_o2",
    "make_explicit_filter_o4",
    "make_explicit_filter_o6",
    "make_explicit_filter_o8",
    "make_explicit_filter_o10",
]

# Filter coefficients, Gaitonde & Visbal (2000), Table 1:
# order -> (alpha -> (a_0, ..., a_N)). The filter needs -0.5 < alpha <= 0.5; a larger
# alpha damps less, and at 0.5 the filter changes nothing. The blocks below use
# alpha = 0 only.
_COEFFICIENTS: dict[int, Callable[[float], tuple[float, ...]]] = {
    2: lambda a: (1 / 2 + a, 1 / 2 + a),
    4: lambda a: (5 / 8 + 3 * a / 4, 1 / 2 + a, -1 / 8 + a / 4),
    6: lambda a: (
        11 / 16 + 5 * a / 8,
        15 / 32 + 17 * a / 16,
        -3 / 16 + 3 * a / 8,
        1 / 32 - a / 16,
    ),
    8: lambda a: (
        (93 + 70 * a) / 128,
        (7 + 18 * a) / 16,
        (-7 + 14 * a) / 32,
        1 / 16 - a / 8,
        -1 / 128 + a / 64,
    ),
    10: lambda a: (
        (193 + 126 * a) / 256,
        (105 + 302 * a) / 256,
        15 * (-1 + 2 * a) / 64,
        45 * (1 - 2 * a) / 512,
        5 * (-1 + 2 * a) / 256,
        (1 - 2 * a) / 512,
    ),
}


def _is_real(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def filter_coefficients(order: int, alpha: float = 0.0) -> tuple[float, ...]:
    """Return the coefficients of the Gaitonde-Visbal filter at interior points.

    Parameters
    ----------
    order : int
        Order of accuracy: 2, 4, 6, 8 or 10.
    alpha : float, optional
        Free parameter of the filter, ``-0.5 < alpha <= 0.5``; ``0`` (the default)
        gives the explicit filter, ``0.5`` no filtering.

    Returns
    -------
    tuple of float
        ``a_0, ..., a_N`` with ``N = order // 2``, as in Gaitonde and Visbal (2000),
        Table 1; the filter uses ``a_n / 2`` for each of the two neighbours.

    Raises
    ------
    ValueError
        If ``order`` is not 2, 4, 6, 8 or 10, or ``alpha`` is not a number in
        ``(-0.5, 0.5]``.
    """
    if (
        not isinstance(order, int) or order not in _COEFFICIENTS
    ):  # refuses 6.0, equal to 6
        raise ValueError(f"order must be 2, 4, 6, 8 or 10, not {order!r}")
    if not _is_real(alpha) or not -0.5 < alpha <= 0.5:  # False for NaN
        raise ValueError(f"alpha must be a number in (-0.5, 0.5], not {alpha!r}")
    return _COEFFICIENTS[order](float(alpha))


def _check_options(options: Mapping[str, Any]) -> None:
    """Check the options of an explicit filter block: ``alpha`` absent or 0."""
    for key in options:
        if key != "alpha":
            raise SettingsError(f"filter.{key}: unknown option; known options: alpha")
    alpha = options.get("alpha", 0.0)
    if not _is_real(alpha) or (isinstance(alpha, float) and not math.isfinite(alpha)):
        raise SettingsError(f"filter.alpha: must be a number, not {alpha!r}")
    if alpha != 0:
        raise SettingsError(
            f"filter.alpha: the explicit filter has alpha = 0, not {alpha!r}; the "
            "implicit filter (implicit_central_o*) is not implemented yet"
        )


def _make_filter(
    order: int, options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    _check_options(options)
    coefficients = filter_coefficients(order)
    # Weights of the stencil: a_0 for the point itself, a_n / 2 for each of the
    # two neighbours at distance n (as stored in CRUNA).
    a0 = coefficients[0]
    weights = tuple(an / 2 for an in coefficients[1:])
    width = len(weights)
    check_width(grid, width)

    def filter_(f: jax.Array, axis: int) -> jax.Array:
        ax = check_axis(grid, f, axis)
        if not grid.active[ax]:
            return f
        n = grid.n[ax]
        # g is f with `width` more points on each side: point i of f is g[width + i].
        g = fill_edge(f, ax, width)
        # g_i = a_0 f_i + Σ_n (a_n / 2) (f_{i+n} + f_{i-n}) for all points at once;
        # the loop runs over the neighbours, not over the grid points.
        total = a0 * f
        for k, w in enumerate(weights, start=1):
            ahead = lax.slice_in_dim(g, width + k, width + k + n, axis=ax)  # f[i + k]
            behind = lax.slice_in_dim(g, width - k, width - k + n, axis=ax)  # f[i - k]
            total = total + w * (ahead + behind)
        return total

    return filter_


def _docstring(order: int) -> str:
    return f"""Make the explicit Padé-type central filter of order {order}.

    Parameters
    ----------
    options : Mapping
        Options of the ``[filter]`` section; only ``alpha`` is known. It may be
        left out or set to 0, the value of the explicit filter (CRUNA's default is
        0.35, an implicit filter).
    grid : Grid
        The grid.
    fill_edge : FillEdge
        Edge-layer filler of the ``parallelism`` block.

    Returns
    -------
    Filter
        ``filter(f, axis)``: ``f`` filtered along ``axis`` (0, 1 or 2 for ``x1``,
        ``x2``, ``x3``), with the shape and type of ``f``; ``f`` itself along an
        inactive axis.

    Raises
    ------
    SettingsError
        If an option other than ``alpha`` is given, ``alpha`` is not 0, or an
        active axis has fewer than {order + 1} grid points.
    ValueError
        From ``filter``, if ``axis`` is not 0, 1 or 2, or ``f`` does not have three
        axes with ``grid.n[axis]`` points along ``axis``.
    """


@register("filter", "explicit_central_o2")
def make_explicit_filter_o2(  # noqa: D103
    options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    return _make_filter(2, options, grid, fill_edge)


@register("filter", "explicit_central_o4")
def make_explicit_filter_o4(  # noqa: D103
    options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    return _make_filter(4, options, grid, fill_edge)


@register("filter", "explicit_central_o6")
def make_explicit_filter_o6(  # noqa: D103
    options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    return _make_filter(6, options, grid, fill_edge)


@register("filter", "explicit_central_o8")
def make_explicit_filter_o8(  # noqa: D103
    options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    return _make_filter(8, options, grid, fill_edge)


@register("filter", "explicit_central_o10")
def make_explicit_filter_o10(  # noqa: D103
    options: Mapping[str, Any], grid: Grid, fill_edge: FillEdge
) -> Filter:
    return _make_filter(10, options, grid, fill_edge)


for _order, _make in (
    (2, make_explicit_filter_o2),
    (4, make_explicit_filter_o4),
    (6, make_explicit_filter_o6),
    (8, make_explicit_filter_o8),
    (10, make_explicit_filter_o10),
):
    _make.__doc__ = _docstring(_order)
