"""HDF5 output: one self-describing file ``snapshots.h5`` per run.

Layout of the file (format version 1):

- attributes ``crunja_version``, ``format_version``, ``precision``,
  ``settings_json`` (the resolved settings as JSON) and one attribute per entry of
  the run information, such as ``dt`` and ``cfl``;
- ``grid/x1``, ``grid/x2``, ``grid/x3``: coordinates of the grid points in the
  run's precision, unit ``m``;
- ``time`` (float64) and ``step`` (int64): one entry per snapshot;
- ``fields/<name>``: shape ``(n_snapshots, n1, n2, n3)`` in the run's precision,
  growing along the first axis, with the attributes ``unit``, ``position`` and
  ``symbol`` of the field; files written before the symbol was stored lack it.

A snapshot of a field is one chunk of the dataset, or several if it is larger than
1 GiB: HDF5 1.x neither writes nor reads chunks of 4 GiB or more. Chunks are pieces
of a dataset inside the file; HDF5 puts them together when the data is read.

Only ``fields/`` holds snapshots, so other field data, such as a full record for a
restart, can be added next to it later.

The file is opened without HDF5's file locking. With locking, a program that holds
the file open for reading, such as a notebook or a file viewer, makes the next
append of the running simulation fail. Without it, nothing keeps two runs from
writing the same file at once, and a reader that reads during an append can find
the last snapshot incomplete: :func:`read` leaves such a snapshot out. The
environment variable ``HDF5_USE_FILE_LOCKING`` overrides this choice of crunja.
"""

import contextlib
import json
import math
import operator
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import crunja
from crunja.geometry import Grid, coordinates
from crunja.io.base import OutputFormat, RunData, Snapshots
from crunja.registry import register
from crunja.settings import AXES, Settings, SettingsError
from crunja.state import FieldSpec, State

__all__ = ["FILE_NAME", "FORMAT_VERSION", "HDF5", "append", "create", "read"]

FILE_NAME = "snapshots.h5"
"""The file in the run folder."""

FORMAT_VERSION = 1
"""Version of the layout; a reader refuses files of a newer version."""

# Attributes of the file that are not run information.
_FIXED_ATTRIBUTES = ("crunja_version", "format_version", "precision", "settings_json")

# Largest chunk of a field; HDF5 1.x needs less than 4 GiB.
_MAX_CHUNK_BYTES = 2**30

_PRECISION_OF = {np.dtype(np.float32): "single", np.dtype(np.float64): "double"}


# --- the file -------------------------------------------------------------------------


def _open(path: Path, mode: str) -> h5py.File:
    """Open the file without HDF5's file locking.

    Without locking, a reader in another program cannot make an append fail. HDF5
    shares a file between the handles of one process, though, and refuses to open it
    without locking while a handle with locking holds it.
    """
    try:
        return h5py.File(path, mode, locking=False)
    except OSError as error:
        if "already open" not in str(error) and "locking" not in str(error):
            raise
        raise OSError(
            f"cannot open {str(path)!r}: it is open in this process with other "
            "settings (h5py, xarray or another library); close it: crunja opens the "
            f"file without file locking ({error})"
        ) from error


# --- create ---------------------------------------------------------------------------


def _run_info(run_info: Mapping[str, float]) -> dict[str, float]:
    """Check the run information: names free for attributes, finite numbers."""
    checked = {}
    for name, value in run_info.items():
        if not isinstance(name, str) or not name or name in _FIXED_ATTRIBUTES:
            raise ValueError(
                f"run_info: {name!r} cannot name an entry; names must be non-empty and "
                f"other than {', '.join(_FIXED_ATTRIBUTES)}"
            )
        try:
            if isinstance(value, bool | np.bool_ | str | bytes):
                raise TypeError
            number = float(value)  # also a NumPy or JAX number
        except (TypeError, ValueError):
            number = math.nan
        if not math.isfinite(number):
            raise ValueError(f"run_info: {name} must be a finite number, not {value!r}")
        checked[name] = number
    return checked


def _chunk_shape(n: Sequence[int], dtype: np.dtype) -> tuple[int, ...]:
    """Split the grid into equal chunks of at most ``_MAX_CHUNK_BYTES``.

    The grid is split along ``x1``, where a chunk is contiguous in memory, and along
    ``x2`` and then ``x3`` only if a single layer is still too large. The parts are
    equal up to rounding, because HDF5 stores the chunk at the end of an axis in full
    size.
    """
    chunk = list(n)
    for axis in range(len(chunk)):
        layer = math.prod(chunk) // chunk[axis] * dtype.itemsize  # bytes
        layers = max(_MAX_CHUNK_BYTES // layer, 1)  # that fit into one chunk
        parts = math.ceil(n[axis] / layers)
        chunk[axis] = math.ceil(n[axis] / parts)
    return tuple(chunk)


def create(
    run_dir: str | os.PathLike[str],
    settings: Settings,
    grid: Grid,
    fields: Sequence[FieldSpec],
    run_info: Mapping[str, float],
) -> None:
    """Create ``snapshots.h5`` in the run folder, without snapshots.

    Parameters
    ----------
    run_dir : str or path-like
        The folder of the run; made if it does not exist.
    settings : Settings
        The settings of the run; ``settings.io.fields`` selects the fields written.
    grid : Grid
        The grid; its type is the type the fields are stored in.
    fields : sequence of FieldSpec
        The fields of the equations.
    run_info : Mapping[str, float]
        Numbers about the run that the settings do not hold, such as ``dt`` and
        ``cfl``; each becomes an attribute of the file.

    Raises
    ------
    SettingsError
        If ``settings.io.fields`` names a field the equations do not have.
    ValueError
        If ``run_info`` has an entry that is not a finite number, or a name that is
        taken.
    FileExistsError
        If the file exists; whoever starts the run decides whether to remove it.
    """
    path = Path(run_dir) / FILE_NAME
    specs = {spec.name: spec for spec in fields}
    selected = list(specs) if settings.io.fields is None else list(settings.io.fields)
    unknown = [name for name in selected if name not in specs]
    if unknown:
        raise SettingsError(
            f"io.fields: no field named {', '.join(map(repr, unknown))}; the "
            f"equations have {', '.join(specs)}"
        )
    info = _run_info(run_info)
    if path.exists():
        raise FileExistsError(f"{str(path)!r} exists; remove this earlier output first")
    path.parent.mkdir(parents=True, exist_ok=True)

    f = _open(path, "x")  # "x": fails if the file appeared in the meantime
    try:
        f.attrs["crunja_version"] = crunja.__version__
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["precision"] = _PRECISION_OF[np.dtype(grid.dtype)]
        f.attrs["settings_json"] = json.dumps(settings.resolved)
        for name, value in info.items():
            f.attrs[name] = value
        for axis, x in zip(AXES, coordinates(grid), strict=True):
            f.create_dataset(f"grid/{axis}", data=np.asarray(x)).attrs["unit"] = "m"
        # The time is written last in an append; an entry that still holds the fill
        # value NaN belongs to a snapshot that was not finished.
        f.create_dataset(
            "time", (0,), np.float64, maxshape=(None,), chunks=True, fillvalue=np.nan
        )
        f.create_dataset("step", (0,), np.int64, maxshape=(None,), chunks=True)
        for name in selected:
            # Grows by one snapshot per append; no chunk holds more than one snapshot,
            # so an append never writes into an earlier one.
            dataset = f.create_dataset(
                f"fields/{name}",
                (0, *grid.n),
                grid.dtype,
                maxshape=(None, *grid.n),
                chunks=(1, *_chunk_shape(grid.n, np.dtype(grid.dtype))),
            )
            dataset.attrs["unit"] = specs[name].unit
            dataset.attrs["position"] = np.asarray(specs[name].position, np.float64)
            dataset.attrs["symbol"] = specs[name].symbol
    except BaseException:
        with contextlib.suppress(Exception):
            f.close()
        path.unlink(missing_ok=True)  # no half-made file is left behind
        raise
    f.close()


# --- append ---------------------------------------------------------------------------


def _complete(f: h5py.File, names: Sequence[str]) -> int:
    """Count the snapshots complete in ``time``, ``step`` and the named fields."""
    lengths = [f["time"].shape[0], f["step"].shape[0]]
    lengths += [f["fields"][name].shape[0] for name in names]
    n = min(lengths)
    while n and np.isnan(f["time"][n - 1]):  # grown, but its time never written
        n -= 1
    return n


def append(run_dir: str | os.PathLike[str], state: State, t: float, step: int) -> None:
    """Add one snapshot to ``snapshots.h5``.

    The file is opened and closed again, so it is complete after every snapshot.

    Parameters
    ----------
    run_dir : str or path-like
        The folder of the run.
    state : State
        The fields; every field the file stores must be in it, with the grid's
        shape and the stored type.
    t : float
        Time of the state, in s.
    step : int
        Number of the time step after which the state was taken; larger than the
        step of the last snapshot.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    OSError
        If the file is open in this process with file locking.
    ValueError
        If the state does not fit the file, ``t`` is not finite, or ``step`` is not
        after the last stored step. Nothing is written then.
    """
    path = Path(run_dir) / FILE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{str(path)!r} does not exist; create it first")
    step = operator.index(step)
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"the time of a snapshot must be finite, not {t!r}")

    with _open(path, "r+") as f:
        group = f["fields"]
        values = {}
        for name, dataset in group.items():
            if name not in state:
                raise ValueError(f"the state has no field {name!r}; the file stores it")
            value = np.asarray(state[name])
            if value.shape != dataset.shape[1:]:
                raise ValueError(
                    f"{name} has shape {value.shape}; the file stores shape "
                    f"{dataset.shape[1:]}"
                )
            if value.dtype != dataset.dtype:
                raise ValueError(
                    f"{name} has type {value.dtype}; the file stores {dataset.dtype}"
                )
            values[name] = value
        n = _complete(f, list(group))
        if n and step <= f["step"][n - 1]:
            raise ValueError(
                f"step {step} is not after the last stored step {int(f['step'][n - 1])}"
            )
        # Grow every dataset to n + 1 and write entry n: the fields and the step,
        # then, once they are on disk, the time, which completes the snapshot. An
        # append that did not finish leaves datasets of unequal length or a time of
        # NaN; _complete leaves such a snapshot out, and this append writes over it.
        for name, value in values.items():
            group[name].resize(n + 1, axis=0)
            group[name][n] = value
        f["step"].resize(n + 1, axis=0)
        f["step"][n] = step
        f.flush()
        f["time"].resize(n + 1, axis=0)
        f["time"][n] = t


# --- read -----------------------------------------------------------------------------


def _names(fields: Sequence[str] | None, stored: list[str], path: Path) -> list[str]:
    if fields is None:
        return stored
    if isinstance(fields, str):
        raise TypeError(
            f"fields must be a sequence of names, not the string {fields!r}"
        )
    names = list(fields)
    for name in names:
        if name not in stored:
            raise KeyError(
                f"no field {name!r} in {str(path)!r}; it holds {', '.join(stored)}"
            )
    return names


def _index(value: Any, n: int) -> int:
    """One snapshot number, from 0, negative from the last, as a number from 0."""
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"a snapshot number must be an integer, not {value!r}")
    try:
        i = operator.index(value)
    except TypeError:
        raise TypeError(
            f"a snapshot number must be an integer, not {value!r}"
        ) from None
    if not -n <= i < n:
        raise IndexError(f"snapshot {i} does not exist; the run has {n} snapshots")
    return i % n


def _indices(snapshots: Snapshots, n: int) -> np.ndarray:
    """Turn ``snapshots`` into snapshot numbers from 0, in the order asked for."""
    if snapshots is None:
        return np.arange(n)
    if isinstance(snapshots, slice):
        return np.arange(n)[snapshots]
    if isinstance(snapshots, str | bytes):
        raise TypeError(
            "snapshots must be an integer, a slice or a sequence of integers, not "
            f"{snapshots!r}"
        )
    if isinstance(snapshots, np.ndarray) and snapshots.ndim == 0:
        return np.array([_index(snapshots.item(), n)], dtype=np.int64)
    if isinstance(snapshots, Sequence | np.ndarray):
        return np.array([_index(i, n) for i in snapshots], dtype=np.int64)
    return np.array([_index(snapshots, n)], dtype=np.int64)


def _spec(name: str, dataset: h5py.Dataset) -> FieldSpec:
    """Return the description of a stored field."""
    p1, p2, p3 = (float(p) for p in dataset.attrs["position"])
    return FieldSpec(
        name,
        (p1, p2, p3),
        str(dataset.attrs["unit"]),
        str(dataset.attrs.get("symbol", "")),
    )


def _take(dataset: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    """Read the entries ``indices`` along the first axis of a dataset."""
    if indices.size == 0:
        return np.empty((0, *dataset.shape[1:]), dataset.dtype)
    if np.all(np.diff(indices) == 1):  # consecutive: one read
        return dataset[indices[0] : indices[-1] + 1]
    # HDF5 reads distinct numbers in increasing order only.
    unique, inverse = np.unique(indices, return_inverse=True)
    return dataset[unique.tolist()][inverse]


def read(
    run_dir: str | os.PathLike[str],
    *,
    fields: Sequence[str] | None = None,
    snapshots: Snapshots = None,
) -> RunData:
    """Read ``snapshots.h5`` of a run.

    Only the requested fields and snapshots are read from the file. A snapshot
    that is not complete in every dataset read, because an append did not finish
    or is still writing, is left out.

    Parameters
    ----------
    run_dir : str or path-like
        The folder of the run.
    fields : sequence of str, optional
        Names of the fields to read; all stored fields if None.
    snapshots : int, slice or sequence of int, optional
        Which snapshots to read, as in :func:`crunja.io.read`; all if None.

    Returns
    -------
    RunData
        The settings, coordinates, times, steps, the fields read and their
        descriptions.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    OSError
        If the file is open in this process with file locking.
    ValueError
        If the file is not a crunja snapshot file, or was written in a newer
        format version.
    KeyError
        If a requested field is not stored.
    IndexError
        If a requested snapshot does not exist.
    """
    path = Path(run_dir) / FILE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{str(path)!r} does not exist")
    with _open(path, "r") as f:
        if "format_version" not in f.attrs:
            raise ValueError(
                f"{str(path)!r} is not a crunja snapshot file: it has no format_version"
            )
        version = int(f.attrs["format_version"])
        if version > FORMAT_VERSION:
            raise ValueError(
                f"{str(path)!r} has format version {version}; this crunja reads up to "
                f"version {FORMAT_VERSION}"
            )
        names = _names(fields, list(f["fields"]), path)
        indices = _indices(snapshots, _complete(f, names))
        # [()] reads the whole array into memory.
        x1, x2, x3 = (f["grid"][axis][()] for axis in AXES)
        return RunData(
            settings=json.loads(f.attrs["settings_json"]),
            version=str(f.attrs["crunja_version"]),
            run_info={
                key: float(value)
                for key, value in f.attrs.items()
                if key not in _FIXED_ATTRIBUTES
                and isinstance(value, int | float | np.integer | np.floating)
            },
            x1=x1,
            x2=x2,
            x3=x3,
            time=_take(f["time"], indices),
            step=_take(f["step"], indices),
            fields={name: _take(f["fields"][name], indices) for name in names},
            field_specs={name: _spec(name, f["fields"][name]) for name in names},
        )


HDF5 = register("io", "hdf5")(
    OutputFormat(file_name=FILE_NAME, create=create, append=append, read=read)
)
"""The ``io`` block ``hdf5``."""
