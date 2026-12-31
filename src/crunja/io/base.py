"""The types of an output format and the reader of a run folder."""

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from crunja import registry
from crunja._checks import as_integer
from crunja.geometry import Grid
from crunja.settings import Settings, SettingsError
from crunja.state import FieldSpec, State

__all__ = ["OutputFormat", "RunData", "Snapshots", "read", "stored_field_names"]

type Snapshots = int | slice | Sequence[int] | None
"""Which snapshots to read: one number, a slice, several numbers, or all (None)."""


class RunData(NamedTuple):
    """The output of a run, as read back from its folder.

    Attributes
    ----------
    settings : dict
        The resolved settings of the run; :func:`crunja.load_settings` takes them.
    version : str
        The crunja version that wrote the output.
    run_info : dict of str to float
        Numbers about the run that the settings do not hold, such as the time step
        ``dt`` and the CFL number ``cfl``.
    x1, x2, x3 : numpy.ndarray
        Coordinates of the grid points along each direction, in m.
    time : numpy.ndarray
        Time of each snapshot read, in s.
    step : numpy.ndarray
        Number of the time step after which each snapshot was taken; 0 is the
        initial state.
    fields : dict of str to numpy.ndarray
        The fields read, each of shape ``(n_snapshots, n1, n2, n3)``.
    field_specs : dict of str to FieldSpec
        The description of each field read: position, unit and symbol.
    """

    settings: dict[str, Any]
    version: str
    run_info: dict[str, float]
    x1: np.ndarray
    x2: np.ndarray
    x3: np.ndarray
    time: np.ndarray
    step: np.ndarray
    fields: dict[str, np.ndarray]
    field_specs: dict[str, FieldSpec]


class OutputFormat(NamedTuple):
    """An ``io`` block: how a run writes its snapshots and how they are read back.

    Attributes
    ----------
    file_name : str
        The file the format writes into the run folder; :func:`read` finds the
        format of a run folder by it. ``create`` makes this file, and ``append`` writes
        into it and never puts a new one in its place: :func:`crunja.run` would take
        the new one for the output of another run and stop.
    create : callable
        ``create(run_dir, settings, grid, fields, run_info)`` starts the output of a
        run in the folder ``run_dir``: the settings, the grid, which of the
        ``fields`` (a sequence of :class:`~crunja.state.FieldSpec`) are written, and
        ``run_info``, a mapping of names to numbers such as ``dt`` and ``cfl``. It
        raises ``FileExistsError`` if the file exists.
    append : callable
        ``append(run_dir, state, t, step)`` adds the snapshot of ``state`` at time
        ``t`` after time step ``step``. It raises an ``OSError`` if it cannot write,
        and leaves the snapshots written before readable where it can;
        :func:`crunja.run` then stops with a message.
    read : callable
        ``read(run_dir, *, fields=None, snapshots=None)`` returns a
        :class:`RunData`, as :func:`read` describes.
    """

    file_name: str
    create: Callable[
        [
            str | os.PathLike[str],
            Settings,
            Grid,
            Sequence[FieldSpec],
            Mapping[str, float],
        ],
        None,
    ]
    append: Callable[[str | os.PathLike[str], State, float, int], None]
    read: Callable[..., RunData]


def stored_field_names(settings: Settings, fields: Sequence[FieldSpec]) -> list[str]:
    """Return the names of the fields a run writes, those of ``io.fields`` or all.

    Parameters
    ----------
    settings : Settings
        The settings of the run.
    fields : sequence of FieldSpec
        The fields of the equations.

    Returns
    -------
    list of str
        The names, in the order of ``io.fields`` or of the equations.

    Raises
    ------
    SettingsError
        If ``io.fields`` names a field the equations do not have.
    """
    names = [spec.name for spec in fields]
    if settings.io.fields is None:
        return names
    unknown = [name for name in settings.io.fields if name not in names]
    if unknown:
        raise SettingsError(
            f"io.fields: no field named {', '.join(map(repr, unknown))}; the "
            f"equations have {', '.join(names)}"
        )
    return list(settings.io.fields)


def snapshot_number(value: object, n: int) -> int:
    """Return ``value`` as a snapshot number from 0 to ``n - 1``.

    A negative value counts from the last of the ``n`` snapshots. It is a TypeError if
    ``value`` is no integer and an IndexError if there is no such snapshot.
    """
    number = as_integer(value)
    if number is None:
        raise TypeError(f"a snapshot number must be an integer, not {value!r}")
    if n == 0:
        raise IndexError("the run has no snapshot yet")
    if not -n <= number < n:
        raise IndexError(f"snapshot {number} does not exist; the run has {n} snapshots")
    return number % n


def read(
    run_dir: str | os.PathLike[str],
    *,
    fields: Sequence[str] | None = None,
    snapshots: Snapshots = None,
) -> RunData:
    """Read the output of a run from its folder.

    The output format is found from the files in the folder: each registered
    ``io`` block names the file it writes (``snapshots.h5`` for ``hdf5``).

    Parameters
    ----------
    run_dir : str or path-like
        The folder of the run.
    fields : sequence of str, optional
        Names of the fields to read; all stored fields if None.
    snapshots : int, slice or sequence of int, optional
        Which snapshots to read, counted from 0 in the order they were written;
        negative numbers count from the last. All snapshots if None. The result
        keeps the snapshot axis, also for a single number.

    Returns
    -------
    RunData
        The settings, coordinates, times, steps, the fields read and their
        descriptions.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist or holds no output of a registered format.
    ValueError
        If the folder holds the output of more than one format.
    KeyError
        If a requested field is not stored.
    IndexError
        If a requested snapshot does not exist.
    """
    folder = Path(run_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"no run folder {str(folder)!r}")
    formats = [
        block
        for block in (registry.get("io", name) for name in registry.available("io"))
        if isinstance(block, OutputFormat)
    ]
    file_names = [f.file_name for f in formats]
    found = [f for f in formats if (folder / f.file_name).exists()]
    if not found:
        raise FileNotFoundError(
            f"no output in {str(folder)!r}: none of {', '.join(sorted(file_names))}"
        )
    if len(found) > 1:
        raise ValueError(
            f"{str(folder)!r} holds the output of several formats "
            f"({', '.join(f.file_name for f in found)}); read it with the read of "
            "one of them"
        )
    return found[0].read(folder, fields=fields, snapshots=snapshots)
