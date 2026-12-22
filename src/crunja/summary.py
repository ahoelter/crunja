"""The summary of a run: what it computes, one line per section of its settings.

It is written from the settings stored with the run, which hold every option its blocks
used, with the defaults. A new section, block or option therefore appears without a
change here. The lines of the known sections add what follows from the settings, such as
the grid spacing and the end time, and put the units.
"""

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from crunja.settings import AXES

if TYPE_CHECKING:
    from crunja.simulation import Simulation

__all__ = ["describe"]

# The order of the lines; sections not named here follow at the end.
_ORDER = (
    "case",
    "equations",
    "material",
    "geometry",
    "discretisation",
    "parallelism",
    "filter",
    "time",
    "initial_condition",
    "io",
)

# A list with more values is cut to its first ones; the output file holds them all.
_LONGEST_LIST = 10


def _text(value: Any) -> str:
    """Return a value on one line, as in the settings file.

    Strings have quotes only where they are needed to read the line: if they are empty
    or hold a line break or a character that separates entries.
    """
    if isinstance(value, str):
        if value.isprintable() and value and not set(value) & set(',=[]{}"'):
            return value
        return json.dumps(value, ensure_ascii=not value.isprintable())
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k} = {_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list | tuple):
        if len(value) > _LONGEST_LIST:
            first = ", ".join(_text(v) for v in value[:3])
            return f"[{first}, ... {len(value)} values]"
        return "[" + ", ".join(_text(v) for v in value) + "]"
    return str(value)


def _numbers(values: Sequence[float], digits: int = 6) -> str:
    """Return the one number all values share, or the list of them."""
    texts = [f"{v:.{digits}g}" for v in values]
    return texts[0] if len(set(texts)) == 1 else "[" + ", ".join(texts) + "]"


def _geometry(sim: "Simulation", table: dict[str, Any]) -> list[str]:
    grid = sim.grid
    active = [name for name, on in zip(AXES, grid.active, strict=True) if on]
    inactive = [name for name in AXES if name not in active]
    spacings = [dx for dx, on in zip(grid.dx, grid.active, strict=True) if on]
    for key in ("n", "x_min", "x_max"):
        del table[key]
    parts = [
        " x ".join(str(n) for n in grid.n) + " points",
        f"dx = {_numbers(spacings)} m",
        f"box {_numbers(grid.x_min, 10)} to {_numbers(grid.x_max, 10)} m",
        # Every direction with more than one point is periodic so far.
        f"periodic in {', '.join(active)}",
    ]
    if inactive:
        parts.append(f"inactive in {', '.join(inactive)}")
    return parts


def _material(table: dict[str, Any]) -> list[str]:
    units = {"rho0": "kg/m^3", "p0": "Pa", "c0": "m/s"}
    return [f"{key} = {table.pop(key):.6g} {unit}" for key, unit in units.items()]


def _filter_interval(every: Sequence[int]) -> str:
    """Return how often the filter acts; ``every`` holds one interval per direction."""
    if len(set(every)) > 1:
        return f"every = {_text(every)}"
    if every[0] == 0:
        return "never applied (every = 0)"
    return "every step" if every[0] == 1 else f"every {every[0]} steps"


def _time(sim: "Simulation", table: dict[str, Any]) -> list[str]:
    steps = table.pop("steps")
    table.pop("dt", None)  # a run given by its CFL number stores no dt
    end = f"end at {steps * sim.dt:.6g} s"
    return [f"{steps} steps", f"dt = {sim.dt:.6g} s", end]


def _io(table: dict[str, Any]) -> list[str]:
    fields = table.pop("fields", None)
    return [
        f"{table.pop('format')} in {_text(table.pop('directory'))}",
        "all fields" if fields is None else f"fields = {_text(fields)}",
    ]


def _line(sim: "Simulation", section: str, stored: Any) -> str:
    """Return the line of one section: its block, derived values, then the options."""
    if not isinstance(stored, Mapping):  # such as a list of tables
        return f"{section}: {_text(stored)}"
    table = dict(stored)  # what is written is taken out; the rest follows at the end
    parts = [_text(table.pop("name"))] if "name" in table else []
    if section == "case":
        parts.append(_text(table.pop("folder")))
    elif section == "equations":
        # Collocated: all fields share the same points of the grid cell.
        collocated = len({field.position for field in sim.fields}) == 1
        parts.append("fields collocated" if collocated else "fields staggered")
    elif section == "material":
        parts += _material(table)
    elif section == "geometry":
        parts += _geometry(sim, table)
    elif section == "filter":
        parts.append(_filter_interval(table.pop("every")))
    elif section == "time":
        parts += _time(sim, table)
    elif section == "io":
        parts += _io(table)
    parts += [f"{key} = {_text(value)}" for key, value in table.items()]
    return f"{section}: {', '.join(parts)}"


def describe(sim: "Simulation") -> str:
    """Return the summary of a run as text, one line per section of its settings.

    Parameters
    ----------
    sim : Simulation
        The run, made with :func:`crunja.build`.

    Returns
    -------
    str
        Lines ``section: block, option = value, ...``, separated by newlines. They
        name every block and every option stored with the run, the options a block
        used by default included, and what follows from them: the grid spacing, the
        periodic directions, whether the fields are collocated or staggered, and the
        end time. A run without a filter has the line ``filter: none``. A list of more
        than ten values is cut to its first ones.
    """
    stored = sim.settings.resolved
    later = [section for section in stored if section not in _ORDER]
    lines = []
    for section in (*_ORDER, *later):
        if section in stored:
            lines.append(_line(sim, section, stored[section]))
        elif section == "filter":
            lines.append("filter: none")
    return "\n".join(lines)
