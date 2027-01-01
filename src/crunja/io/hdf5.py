"""HDF5 output: one self-describing file ``snapshots.h5`` per run.

Layout of the file (format version 1):

- attributes ``crunja_version``, ``format_version`` and ``settings_json`` (the resolved
  settings as JSON);
- ``run_info``: a group with one attribute per entry of the run information, a number
  each, such as ``dt`` and ``cfl``;
- ``grid/x1``, ``grid/x2``, ``grid/x3``: coordinates of the grid points in the
  run's precision, unit ``m``;
- ``time`` (float64, unit ``s``) and ``step`` (int64): one entry per snapshot;
- ``fields/<name>``: shape ``(n_snapshots, n1, n2, n3)`` in the run's precision,
  growing along the first axis, with the attributes ``unit``, ``position`` and
  ``symbol`` of the field.

The time of a snapshot is written last. A snapshot whose time is missing or NaN, or
that is missing in ``step`` or a field, was not finished and does not count.

A snapshot of a field is one chunk of the dataset, or several if it is larger than
1 GiB: HDF5 1.x neither writes nor reads chunks of 4 GiB or more. Chunks are pieces
of a dataset inside the file; HDF5 puts them together when the data is read.

Only ``fields/`` holds snapshots, so other field data, such as a full record for a
restart, can be added next to it later.

The file is opened without HDF5's file locking. With locking, a program that holds
the file open for reading, such as a notebook or a file viewer, makes the next
append of the running simulation fail. Without it, nothing keeps two programs from
writing the same file at once (:func:`crunja.run` stops if another run replaced its
file), and a reader that reads during an append can find
the last snapshot incomplete: :func:`read` leaves such a snapshot out. The
environment variable ``HDF5_USE_FILE_LOCKING`` overrides this choice of crunja.
"""

import contextlib
import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np

import crunja
from crunja.geometry import Grid, coordinates
from crunja.io.base import (
    OutputFormat,
    RunData,
    Snapshots,
    snapshot_number,
    stored_field_names,
)
from crunja.registry import register
from crunja.settings import AXES, Settings
from crunja.state import FieldSpec, State

__all__ = ["FILE_NAME", "FORMAT_VERSION", "HDF5", "append", "create", "read"]

FILE_NAME = "snapshots.h5"
"""The file in the run folder."""

FORMAT_VERSION = 1
"""Version of the layout; a reader refuses files of a newer version."""

# Largest chunk of a field; HDF5 1.x needs less than 4 GiB.
_MAX_CHUNK_BYTES = 2**30

# Free space an append needs besides the fields: for the time, the step and the index
# of the chunks, with a margin.
_EXTRA_BYTES = 2**20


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
        ``cfl``; each becomes an attribute of the group ``run_info``.

    Raises
    ------
    SettingsError
        If ``settings.io.fields`` names a field the equations do not have.
    FileExistsError
        If the file exists; whoever starts the run decides whether to remove it.
    """
    path = Path(run_dir) / FILE_NAME
    specs = {spec.name: spec for spec in fields}
    selected = stored_field_names(settings, fields)
    path.parent.mkdir(parents=True, exist_ok=True)

    f = _open(path, "x")  # "x": fails if the file appeared in the meantime
    try:
        f.attrs["crunja_version"] = crunja.__version__
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["settings_json"] = json.dumps(settings.resolved)
        info = f.create_group("run_info")
        for name, value in run_info.items():
            info.attrs[name] = value
        for axis, x in zip(AXES, coordinates(grid), strict=True):
            f.create_dataset(f"grid/{axis}", data=np.asarray(x)).attrs["unit"] = "m"
        # The time is written last in an append; an entry that still holds the fill
        # value NaN belongs to a snapshot that was not finished.
        f.create_dataset(
            "time", (0,), np.float64, maxshape=(None,), chunks=True, fillvalue=np.nan
        ).attrs["unit"] = "s"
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


def _check_space(path: Path, datasets: Mapping[str, h5py.Dataset]) -> None:
    """Raise an OSError if the disk has no room for one more snapshot."""
    needed = _EXTRA_BYTES
    for dataset in datasets.values():
        # HDF5 stores whole chunks, also at the end of an axis.
        axes = zip(dataset.shape[1:], dataset.chunks[1:], strict=True)
        stored = math.prod(math.ceil(n / chunk) * chunk for n, chunk in axes)
        needed += stored * dataset.dtype.itemsize
    free = shutil.disk_usage(path.parent).free
    if free < needed:
        raise OSError(
            f"not enough free disk space: the snapshot needs {needed / 1e9:.3g} GB, "
            f"{free / 1e9:.3g} GB are free"
        )


def append(run_dir: str | os.PathLike[str], state: State, t: float, step: int) -> None:
    """Add one snapshot to ``snapshots.h5``.

    The file is opened and closed again, so it is complete after every snapshot. If the
    disk has no room for the snapshot, the file is left as it is. A storage quota is not
    seen before writing: if it is reached, HDF5 may leave a file it cannot open again.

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
        If the disk has no room for the snapshot, if writing fails, or if the file is
        open in this process with file locking.
    """
    path = Path(run_dir) / FILE_NAME
    try:
        with _open(path, "r+") as f:
            group = f["fields"]
            _check_space(path, group)
            n = _complete(f, list(group))
            # Grow every dataset to n + 1 and write entry n: the fields and the step,
            # then, once they are written out, the time, which completes the snapshot.
            # An append that did not finish leaves datasets of unequal length or a time
            # of NaN; _complete leaves such a snapshot out, and this append writes over
            # it.
            for name, dataset in group.items():
                dataset.resize(n + 1, axis=0)
                dataset[n] = np.asarray(state[name])
            f["step"].resize(n + 1, axis=0)
            f["step"][n] = step
            f.flush()
            f["time"].resize(n + 1, axis=0)
            f["time"][n] = t
    except RuntimeError as err:
        # h5py raises a plain RuntimeError if flushing or closing the file fails; its
        # subclasses, such as the errors of JAX, do not come from the file.
        if type(err) is not RuntimeError:
            raise
        raise OSError(str(err)) from err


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


def _indices(snapshots: Snapshots, n: int) -> np.ndarray:
    """Turn ``snapshots`` into snapshot numbers from 0, in the order asked for."""
    if snapshots is None:
        return np.arange(n)
    if isinstance(snapshots, slice):
        return np.arange(n)[snapshots]
    several = snapshots if isinstance(snapshots, Sequence | np.ndarray) else [snapshots]
    return np.array([snapshot_number(i, n) for i in several], dtype=np.int64)


def _spec(name: str, dataset: h5py.Dataset) -> FieldSpec:
    """Return the description of a stored field."""
    p1, p2, p3 = (float(p) for p in dataset.attrs["position"])
    return FieldSpec(
        name,
        (p1, p2, p3),
        str(dataset.attrs["unit"]),
        str(dataset.attrs["symbol"]),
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
            run_info={key: float(value) for key, value in f["run_info"].attrs.items()},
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
