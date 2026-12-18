r"""Plots of the output of a run.

The functions take the run folder and read what they show from it, so they also work
while the run is writing it: they show the newest complete snapshot. They draw into
axes of matplotlib and return them; showing or saving the figure is left to the
caller, so several plots fit into one figure.

Labels are written in LaTeX notation, such as ``$x_1\mathrm{~in~m}$``. matplotlib
draws them with its own mathematical text, or with LaTeX after :func:`use_latex`.

matplotlib is needed only here; it is installed with ``pip install "crunja[plot]"``.
"""

import math
import operator
import os
from typing import TYPE_CHECKING, Any

import numpy as np

from crunja.io import read
from crunja.state import FieldSpec

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["plot_slice", "use_latex"]

_AXES = ("x1", "x2", "x3")

# Characters of a field name that LaTeX and matplotlib's math text would read as
# commands, written so that both draw them as they are.
_NAME_ESCAPES = str.maketrans({c: "\\" + c for c in "_%#{}$"} | {" ": "\\ "})
# A unit is math notation, as kg/m^3; only these characters are written as they are.
_UNIT_ESCAPES = str.maketrans({c: "\\" + c for c in "%#"} | {" ": "\\ "})


def _pyplot() -> Any:
    """Return ``matplotlib.pyplot``, or say how to install it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            'the plots of crunja need matplotlib: pip install "crunja[plot]"'
        ) from err
    return plt


def _math(axis: str) -> str:
    """Return the name of a direction as a symbol, ``x1`` -> ``x_1``."""
    return f"{axis[0]}_{axis[1]}"


def _snapshot_number(snapshot: Any, n: int) -> int:
    """Return the snapshot number from 0; negative numbers count from the last."""
    if isinstance(snapshot, bool | np.bool_):
        raise TypeError(f"snapshot must be one integer, not {snapshot!r}")
    try:
        number = operator.index(snapshot)
    except TypeError:
        raise TypeError(f"snapshot must be one integer, not {snapshot!r}") from None
    if n == 0:
        raise IndexError("the run has no snapshot yet")
    if not -n <= number < n:
        raise IndexError(f"snapshot {number} does not exist; the run has {n} snapshots")
    return number % n


def _plane(
    coordinates: np.ndarray, box: tuple[float, float], at: float | None, normal: str
) -> int:
    """Return the index of the grid plane nearest to ``at``, by default the middle."""
    low, high = box
    if at is None:
        at = (low + high) / 2
    elif not low <= at <= high:
        raise ValueError(
            f"at = {at} lies outside the box, which spans {normal} from {low:g} to "
            f"{high:g} m"
        )
    # The box is periodic: x_max is the plane x_min, so distances wrap around.
    distance = np.abs(coordinates - at)
    distance = np.minimum(distance, (high - low) - distance)
    return int(np.argmin(distance))


def _label(spec: FieldSpec) -> str:
    """Return the label of a field: its symbol, or its name, and its unit."""
    symbol = spec.symbol or rf"\mathrm{{{spec.name.translate(_NAME_ESCAPES)}}}"
    if not spec.unit:
        return f"${symbol}$"
    return rf"${symbol}\mathrm{{~in~{spec.unit.translate(_UNIT_ESCAPES)}}}$"


def plot_slice(
    run_dir: str | os.PathLike[str],
    field: str = "pressure",
    *,
    snapshot: int = -1,
    normal: str = "x3",
    at: float | None = None,
    vmax: float | None = None,
    cmap: Any = "RdBu_r",
    ax: "Axes | None" = None,
) -> "Axes":
    """Show a plane through a stored field.

    Parameters
    ----------
    run_dir : str or path-like
        The folder of the run.
    field : str, optional
        Name of the field, ``pressure`` by default.
    snapshot : int, optional
        Number of the snapshot, from 0; negative numbers count from the last, which is
        the default.
    normal : {"x1", "x2", "x3"}, optional
        The direction across the plane; ``x3`` by default.
    at : float, optional
        Position of the plane along ``normal`` in m, from ``x_min`` to ``x_max``; the
        nearest grid plane is shown. The box is periodic, so ``x_max`` is the plane
        ``x_min``. By default the middle of the box. For a direction with one grid
        point, its plane is shown, so the default shows a 2D run.
    vmax : float, optional
        The colours span ``-vmax`` to ``vmax``. By default the largest absolute finite
        value in the plane, so zero is the middle of the colour map; 1 for a plane
        that is zero.
    cmap : str or Colormap, optional
        The colour map, ``RdBu_r`` (blue, white, red) by default.
    ax : matplotlib.axes.Axes, optional
        The axes to draw into; by default a new figure, whose layout keeps title,
        labels and colour bar apart.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plane and a colour bar. The title names the time in ms, the
        number of the snapshot and the position of the plane.

    Raises
    ------
    FileNotFoundError
        If the folder holds no output.
    KeyError
        If the field is not stored.
    IndexError
        If the snapshot does not exist.
    TypeError
        If ``snapshot`` is not one integer.
    ValueError
        If ``normal`` is not a direction, ``at`` lies outside the box, ``vmax`` is not
        a finite number > 0, the plane has only one grid point along one of its
        directions or, without ``vmax``, no finite value; or if the output cannot be
        read, see :func:`crunja.read`.
    ImportError
        If matplotlib is not installed.

    Notes
    -----
    The whole snapshot of the field is read to show one plane.

    The colour bar shows the symbol of the field, or its name, and its unit, both as
    LaTeX math. A name is shown as it is; a unit is math notation, so ``kg/m^3`` has a
    superscript. LaTeX may refuse other characters in names and units, such as ``&``,
    ``^`` or ``~`` in a name, or letters outside ASCII.
    """
    plt = _pyplot()
    if normal not in _AXES:
        raise ValueError(f"normal must be one of x1, x2, x3, not {normal!r}")
    if vmax is not None and not (math.isfinite(vmax) and vmax > 0):
        raise ValueError(f"vmax must be a finite number > 0, not {vmax!r}")

    # The times only, to find the snapshot; the field is then read for it alone.
    times = read(run_dir, fields=[]).time
    number = _snapshot_number(snapshot, len(times))
    data = read(run_dir, fields=[field], snapshots=[number])
    spec = data.field_specs[field]

    axis = _AXES.index(normal)
    across, up = (a for a in _AXES if a != normal)
    coordinates = {"x1": data.x1, "x2": data.x2, "x3": data.x3}
    for direction in (across, up):
        if coordinates[direction].size == 1:
            raise ValueError(
                f"{direction} has one grid point, so the plane is a line; choose "
                f"normal = {direction!r}"
            )
    geometry = data.settings["geometry"]
    box = (geometry["x_min"][axis], geometry["x_max"][axis])
    index = _plane(coordinates[normal], box, at, normal)
    values = np.take(data.fields[field][0], index, axis=axis)  # axes: across, up

    if vmax is None:
        finite = np.abs(values[np.isfinite(values)])
        if finite.size == 0:
            raise ValueError(
                f"the plane of {field} has no finite value; give vmax to show it"
            )
        vmax = float(finite.max()) or 1.0  # a field that is zero: any range shows it
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    # One cell per grid point, centred on it.
    mesh = ax.pcolormesh(
        coordinates[across],
        coordinates[up],
        values.T,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        shading="nearest",
    )
    ax.set_aspect("equal")
    ax.set_xlabel(rf"${_math(across)}\mathrm{{~in~m}}$")
    ax.set_ylabel(rf"${_math(up)}\mathrm{{~in~m}}$")
    ax.figure.colorbar(mesh, ax=ax, label=_label(spec))
    time = float(data.time[0]) * 1e3  # ms
    position = float(coordinates[normal][index])
    # All in mathematical text, so that LaTeX draws it in one font.
    ax.set_title(
        rf"$t = {time:.4g}\mathrm{{~ms,~snapshot~}}{number}\mathrm{{,~}}"
        rf"{_math(normal)} = {position:.4g}\mathrm{{~m}}$"
    )
    return ax


def use_latex(font_size: float | None = None) -> None:
    """Draw the text of all following plots with LaTeX, as in a publication.

    It sets the matplotlib settings ``text.usetex`` and ``text.latex.preamble``
    (replaced by one that loads ``amsmath``) and, if given, ``font.size``; nothing
    else. A LaTeX installation is needed. Use ``matplotlib.rc_context`` to limit the
    change to a part of a script.

    Parameters
    ----------
    font_size : float, optional
        Font size in points; unchanged by default.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    plt = _pyplot()
    plt.rc("text", usetex=True)
    plt.rc("text.latex", preamble=r"\usepackage{amsmath}")
    if font_size is not None:
        plt.rc("font", size=font_size)
