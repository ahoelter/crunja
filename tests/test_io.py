import dataclasses
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

import crunja
from crunja import io, registry
from crunja.equations.linear_acoustic_p_u import FIELDS
from crunja.geometry import coordinates, make_grid
from crunja.io import OutputFormat, RunData, hdf5
from crunja.io.hdf5 import FILE_NAME, HDF5
from crunja.settings import PRECISIONS, SettingsError, load_settings
from crunja.state import FieldSpec

NAMES = [spec.name for spec in FIELDS]
RUN_INFO = {"dt": 1.25e-5, "cfl": 0.5}


def setup(minimal_settings, precision="single", fields=None):
    """Settings and a small grid with unequal sizes; ``fields`` sets ``io.fields``."""
    minimal_settings["geometry"]["n"] = [4, 5, 6]
    minimal_settings["discretization"]["precision"] = precision
    if fields is None:
        del minimal_settings["io"]["fields"]
    else:
        minimal_settings["io"]["fields"] = fields
    settings = load_settings(minimal_settings)
    return settings, make_grid(settings.geometry, PRECISIONS[precision])


def random_state(grid, seed):
    rng = np.random.default_rng(seed)
    return {
        name: jnp.asarray(rng.standard_normal(grid.n), grid.dtype) for name in NAMES
    }


def write(run_dir, settings, grid, steps=(0, 20, 40), fields=FIELDS):
    """Create the file and append one random state per step; return the states."""
    HDF5.create(run_dir, settings, grid, fields, RUN_INFO)
    states = []
    for i, step in enumerate(steps):
        state = random_state(grid, i)
        HDF5.append(run_dir, state, step * RUN_INFO["dt"], step)
        states.append(state)
    return states


# --- the format as a building block ---------------------------------------------------


def test_registered_as_io_hdf5():
    assert registry.get("io", "hdf5") is HDF5
    assert isinstance(HDF5, OutputFormat)
    assert HDF5.file_name == FILE_NAME == "snapshots.h5"


def test_exports():
    assert crunja.read is io.read


# --- writing and reading back ---------------------------------------------------------


def test_round_trip(minimal_settings, tmp_path, precision):
    settings, grid = setup(minimal_settings, precision)
    states = write(tmp_path, settings, grid)

    data = io.read(tmp_path)

    assert isinstance(data, RunData)
    assert set(data.fields) == set(NAMES)
    for name in NAMES:
        assert data.fields[name].dtype == grid.dtype
        assert data.fields[name].shape == (3, 4, 5, 6)
        for k, state in enumerate(states):
            np.testing.assert_array_equal(data.fields[name][k], np.asarray(state[name]))
    np.testing.assert_array_equal(data.step, [0, 20, 40])
    np.testing.assert_array_equal(data.time, [0.0, 20 * 1.25e-5, 40 * 1.25e-5])
    assert data.time.dtype == np.float64 and data.step.dtype == np.int64
    for axis, x in enumerate((data.x1, data.x2, data.x3)):
        assert x.dtype == grid.dtype
        np.testing.assert_array_equal(x, np.asarray(coordinates(grid)[axis]))
    assert data.version == crunja.__version__
    assert data.run_info == RUN_INFO
    # The stored settings are the resolved settings and load again to the same run.
    assert data.settings == json.loads(json.dumps(settings.resolved))
    assert load_settings(data.settings) == settings


def test_file_describes_itself(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    fields = (*FIELDS[:1], FieldSpec("velocity_1", (0.5, 0.0, 0.0), "m/s"))
    HDF5.create(tmp_path, settings, grid, fields, RUN_INFO)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f.attrs["format_version"] == 1
        assert f.attrs["crunja_version"] == crunja.__version__
        assert dict(f["run_info"].attrs) == RUN_INFO
        assert json.loads(f.attrs["settings_json"])["geometry"]["n"] == [4, 5, 6]
        assert f["fields/pressure"].attrs["unit"] == "Pa"
        assert list(f["fields/velocity_1"].attrs["position"]) == [0.5, 0.0, 0.0]
        assert f["grid/x1"].attrs["unit"] == "m"
        # One snapshot per chunk, growing along the first axis.
        assert f["fields/pressure"].chunks == (1, 4, 5, 6)
        assert f["fields/pressure"].maxshape == (None, 4, 5, 6)


@pytest.mark.parametrize(
    ("n", "dtype", "chunk"),
    [
        ((4, 5, 6), np.float32, (4, 5, 6)),
        ((1024, 512, 512), np.float32, (1024, 512, 512)),  # 1 GiB, the limit
        ((1025, 512, 512), np.float32, (513, 512, 512)),  # halves, not 1024 + 1
        ((1024, 1024, 1024), np.float32, (256, 1024, 1024)),
        ((1024, 1024, 1024), np.float64, (128, 1024, 1024)),
        ((2, 40000, 40000), np.float32, (1, 6667, 40000)),  # x1 alone does not do
        ((1, 40000, 40000), np.float32, (1, 6667, 40000)),
        ((40000, 1, 40000), np.float32, (6667, 1, 40000)),
        ((1, 1, 2**29), np.float32, (1, 1, 2**28)),
    ],
)
def test_large_snapshots_are_split_into_chunks(n, dtype, chunk):
    # HDF5 1.x has no chunks of 4 GiB or more.
    assert hdf5._chunk_shape(n, np.dtype(dtype)) == chunk
    assert math.prod(chunk) * np.dtype(dtype).itemsize <= 2**30


def test_attributes_a_later_version_adds_do_not_matter(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid)
    with h5py.File(tmp_path / FILE_NAME, "r+") as f:
        f.attrs["device"] = "gpu"
    assert io.read(tmp_path).run_info == RUN_INFO


def test_time_has_a_unit(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f["time"].attrs["unit"] == "s"


def test_file_for_a_large_grid(minimal_settings, tmp_path):
    # No snapshot is written, so the file stays small.
    settings, _ = setup(minimal_settings)
    geometry = dataclasses.replace(settings.geometry, n=(1024, 1024, 1024))
    grid = make_grid(geometry, jnp.float32)
    HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f["fields/pressure"].shape == (0, 1024, 1024, 1024)
        assert f["fields/pressure"].chunks == (1, 256, 1024, 1024)


@pytest.mark.parametrize(
    ("max_bytes", "chunk"),
    [
        (3 * 5 * 6 * 4, (2, 5, 6)),  # 4 = 2 + 2 along x1
        (2 * 6 * 4, (1, 2, 6)),  # 5 = 2 + 2 + 1 along x2: the last chunk is not full
        (4 * 4, (1, 1, 3)),
    ],
)
def test_round_trip_with_split_snapshots(
    minimal_settings, tmp_path, monkeypatch, max_bytes, chunk
):
    monkeypatch.setattr(hdf5, "_MAX_CHUNK_BYTES", max_bytes)
    settings, grid = setup(minimal_settings)
    states = write(tmp_path, settings, grid)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f["fields/pressure"].chunks == (1, *chunk)
    data = io.read(tmp_path)
    for name in NAMES:
        for k, state in enumerate(states):
            np.testing.assert_array_equal(data.fields[name][k], np.asarray(state[name]))


def test_create_makes_the_folder(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    run_dir = tmp_path / "runs" / "first"
    HDF5.create(run_dir, settings, grid, FIELDS, RUN_INFO)
    assert (run_dir / FILE_NAME).is_file()


def test_create_refuses_existing_file(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid)
    with pytest.raises(FileExistsError):
        HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    assert io.read(tmp_path).step.tolist() == [0, 20, 40]


def test_file_valid_after_each_append(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    assert io.read(tmp_path).fields["pressure"].shape == (0, 4, 5, 6)
    for k in range(3):
        state = random_state(grid, k)
        HDF5.append(tmp_path, state, k * 1e-3, k)
        data = io.read(tmp_path)
        assert data.step.tolist() == list(range(k + 1))
        np.testing.assert_array_equal(data.fields["pressure"][-1], state["pressure"])


def test_append_survives_an_open_reader(minimal_settings, tmp_path):
    # A second process holds the file open for reading with HDF5's default file
    # locking, as a notebook or a file viewer does; the run must still append.
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0,))
    reader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, h5py\n"
            "f = h5py.File(sys.argv[1], 'r')\n"
            "print('open', flush=True)\n"
            "sys.stdin.readline()\n"
            "f.close()\n",
            str(tmp_path / FILE_NAME),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert reader.stdout.readline().strip() == "open"
        state = random_state(grid, 7)
        HDF5.append(tmp_path, state, 1e-3, 1)
        HDF5.append(tmp_path, state, 2e-3, 2)
    finally:
        reader.communicate("close\n", timeout=60)
    assert reader.returncode == 0
    data = io.read(tmp_path)
    assert data.step.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(data.fields["velocity_3"][2], state["velocity_3"])


# --- what is written ------------------------------------------------------------------


def test_field_selection(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings, fields=["pressure", "velocity_2"])
    states = write(tmp_path, settings, grid)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert set(f["fields"]) == {"pressure", "velocity_2"}
    data = io.read(tmp_path)
    assert set(data.fields) == {"pressure", "velocity_2"}
    np.testing.assert_array_equal(data.fields["velocity_2"][1], states[1]["velocity_2"])
    with pytest.raises(KeyError, match="velocity_1.*pressure, velocity_2"):
        io.read(tmp_path, fields=["velocity_1"])


def test_unknown_field_in_settings(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings, fields=["pressure", "density"])
    with pytest.raises(SettingsError, match=r"^io\.fields: .*density.*velocity_3"):
        HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    assert not (tmp_path / FILE_NAME).exists()


def test_append_to_a_missing_file(tmp_path, minimal_settings):
    _, grid = setup(minimal_settings)
    with pytest.raises(FileNotFoundError, match="snapshots.h5"):
        HDF5.append(tmp_path, random_state(grid, 0), 0.0, 0)


@pytest.fixture
def free_space(monkeypatch, tmp_path):
    """Return a function that sets the free space of the disk, in bytes."""

    def set_free(free):
        def disk_usage(path):
            assert path == tmp_path  # the disk of the run folder
            return SimpleNamespace(free=free)

        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

    return set_free


def test_snapshot_without_space_leaves_the_file_as_it_was(
    minimal_settings, tmp_path, free_space, precision
):
    settings, grid = setup(minimal_settings, precision)
    write(tmp_path, settings, grid)
    before = (tmp_path / FILE_NAME).read_bytes()
    # Four fields of 4 x 5 x 6 values, and a margin for the rest of the file.
    value = {"single": 4, "double": 8}[precision]  # bytes
    needed = 4 * 4 * 5 * 6 * value + hdf5._EXTRA_BYTES
    free_space(needed - 1)
    with pytest.raises(OSError, match="not enough free disk space"):
        HDF5.append(tmp_path, random_state(grid, 3), 1.0, 60)
    assert (tmp_path / FILE_NAME).read_bytes() == before
    free_space(needed)
    HDF5.append(tmp_path, random_state(grid, 3), 1.0, 60)
    assert io.read(tmp_path).step.tolist() == [0, 20, 40, 60]


def test_space_is_needed_for_whole_chunks(
    minimal_settings, tmp_path, monkeypatch, free_space
):
    # 5 layers in chunks of 2: HDF5 stores 6 layers.
    monkeypatch.setattr(hdf5, "_chunk_shape", lambda n, dtype: (4, 2, 6))
    settings, grid = setup(minimal_settings, fields=["pressure"])
    HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    free_space(4 * 6 * 6 * 4 + hdf5._EXTRA_BYTES - 1)
    with pytest.raises(OSError, match="not enough free disk space"):
        HDF5.append(tmp_path, random_state(grid, 0), 0.0, 0)


# h5py raises a plain RuntimeError if the disk is full; one of another kind, such as
# those of JAX, does not come from the file.
@pytest.mark.parametrize(
    ("raised", "expected"),
    [(RuntimeError, OSError), (NotImplementedError, NotImplementedError)],
)
def test_failed_flush_is_an_os_error(
    minimal_settings, tmp_path, monkeypatch, raised, expected
):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid)

    def flush(self):
        raise raised("Unable to synchronously flush file")

    monkeypatch.setattr(h5py.File, "flush", flush)
    with pytest.raises(expected, match="flush file"):
        HDF5.append(tmp_path, random_state(grid, 3), 1.0, 60)


# --- what is read ---------------------------------------------------------------------


def test_read_only_the_requested_fields(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    states = write(tmp_path, settings, grid)
    data = io.read(tmp_path, fields=["velocity_2"])
    assert list(data.fields) == ["velocity_2"]
    np.testing.assert_array_equal(data.fields["velocity_2"][2], states[2]["velocity_2"])
    with pytest.raises(TypeError, match="sequence of names"):
        io.read(tmp_path, fields="pressure")


@pytest.mark.parametrize(
    ("snapshots", "expected"),
    [
        (-1, [3]),
        (0, [0]),
        (slice(0, 2), [0, 1]),
        (slice(None, None, -2), [3, 1]),
        (slice(5, 9), []),
        ([0, 2], [0, 2]),
        ([2, 0, 2], [2, 0, 2]),
        (np.array([1, -1]), [1, 3]),
        (np.int64(1), [1]),
    ],
)
def test_snapshot_selection(minimal_settings, tmp_path, snapshots, expected):
    settings, grid = setup(minimal_settings)
    states = write(tmp_path, settings, grid, steps=(0, 1, 2, 3))
    data = io.read(tmp_path, snapshots=snapshots)
    assert data.step.tolist() == expected
    assert data.fields["pressure"].shape == (len(expected), 4, 5, 6)
    for k, index in enumerate(expected):
        np.testing.assert_array_equal(
            data.fields["pressure"][k], states[index]["pressure"]
        )
        assert data.time[k] == index * RUN_INFO["dt"]


@pytest.mark.parametrize(
    ("snapshots", "error"),
    [
        (4, IndexError),
        (-5, IndexError),
        ([0, 4], IndexError),
        (True, TypeError),
        (1.0, TypeError),
        ([0.5], TypeError),
        ("0", TypeError),
    ],
)
def test_invalid_snapshot_selection(minimal_settings, tmp_path, snapshots, error):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0, 1, 2, 3))
    with pytest.raises(error, match="snapshot"):
        io.read(tmp_path, snapshots=snapshots)


@pytest.mark.parametrize(
    "grown", [["fields/pressure"], ["time", "step"], ["time", "fields/velocity_3"]]
)
def test_incomplete_last_snapshot_is_left_out(minimal_settings, tmp_path, grown):
    # An append that stopped half-way (a crash, or a reader that looked at the file
    # in the middle of an append) has grown some datasets and not others.
    settings, grid = setup(minimal_settings)
    states = write(tmp_path, settings, grid, steps=(0, 1))
    with h5py.File(tmp_path / FILE_NAME, "r+") as f:
        for name in grown:
            f[name].resize(3, axis=0)
    data = io.read(tmp_path)
    assert data.step.tolist() == [0, 1] and data.time.shape == (2,)
    assert all(field.shape[0] == 2 for field in data.fields.values())
    # The next append writes over the incomplete snapshot.
    HDF5.append(tmp_path, states[0], 2e-3, 2)
    data = io.read(tmp_path)
    assert data.step.tolist() == [0, 1, 2]
    for name in NAMES:
        assert data.fields[name].shape[0] == 3
        np.testing.assert_array_equal(data.fields[name][2], states[0][name])


def test_output_of_version_0_1_0_is_read():
    # Written by the release on PyPI; this file is never replaced. Four steps of a
    # Gaussian pulse of 10 Pa on 12 x 10 x 8 points, a snapshot every two steps.
    data = io.read(Path(__file__).parent / "data" / "output_0.1.0")
    assert data.version == "0.1.0"
    assert data.settings["initial_condition"]["amplitude"] == 10.0
    dt = 0.00014566691602405424
    assert data.run_info == {"dt": dt, "cfl": 0.5}
    assert data.step.tolist() == [0, 2, 4]
    assert data.time.tolist() == [0.0, 2 * dt, 4 * dt]
    assert [x.shape for x in (data.x1, data.x2, data.x3)] == [(12,), (10,), (8,)]
    assert data.x1[1] == np.float32(0.1)
    assert list(data.fields) == NAMES
    assert all(field.shape == (3, 12, 10, 8) for field in data.fields.values())
    assert data.fields["pressure"].dtype == np.float32
    assert data.fields["pressure"][:, 4, 5, 3].tolist() == [
        0.06737946718931198,
        0.34662365913391113,
        0.07057417929172516,
    ]
    assert data.fields["velocity_1"][2, 4, 5, 3] == np.float32(-0.0005081458948552608)
    assert data.field_specs["pressure"] == FieldSpec(
        "pressure", (0.0, 0.0, 0.0), "Pa", "p'"
    )


def test_newer_format_version_is_refused(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid)
    with h5py.File(tmp_path / FILE_NAME, "r+") as f:
        f.attrs["format_version"] = 2
    with pytest.raises(ValueError, match="format version 2"):
        io.read(tmp_path)


def test_read_missing_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="no run folder .*no-run"):
        io.read(tmp_path / "no-run")
    with pytest.raises(FileNotFoundError, match="snapshots.h5"):
        io.read(tmp_path)  # a folder without output


def test_read_finds_a_registered_format_by_its_file(tmp_path, monkeypatch):
    def read(run_dir, *, fields=None, snapshots=None):
        return ("other", run_dir, fields, snapshots)

    other = OutputFormat("other.dat", lambda *a: None, lambda *a: None, read)
    monkeypatch.setitem(registry._REGISTRY["io"], "other", other)
    # A block that is not an OutputFormat names no file and is passed over.
    monkeypatch.setitem(registry._REGISTRY["io"], "plain", lambda *a: None)
    (tmp_path / "other.dat").touch()
    assert io.read(tmp_path, fields=["pressure"], snapshots=-1) == (
        "other",
        tmp_path,
        ["pressure"],
        -1,
    )
    # Output of two formats in one folder: the reader cannot choose.
    (tmp_path / FILE_NAME).touch()
    with pytest.raises(ValueError, match="other.dat.*snapshots.h5|snapshots.h5.*other"):
        io.read(tmp_path)


def test_time_of_a_snapshot_is_kept_exactly(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    t = math.pi * 1e-4
    HDF5.append(tmp_path, random_state(grid, 0), t, 12)
    assert io.read(tmp_path).time[0] == t


def test_failed_create_leaves_no_file(minimal_settings, tmp_path, monkeypatch):
    settings, grid = setup(minimal_settings)

    def broken(grid):
        raise RuntimeError("disk full")

    monkeypatch.setattr("crunja.io.hdf5.coordinates", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        HDF5.create(tmp_path, settings, grid, FIELDS, RUN_INFO)
    assert not (tmp_path / FILE_NAME).exists()


def test_snapshot_never_written_is_left_out(minimal_settings, tmp_path):
    # Every dataset was grown, but the append stopped before it wrote the time, which
    # it writes last: the snapshot is not complete.
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0, 1))
    with h5py.File(tmp_path / FILE_NAME, "r+") as f:
        for name in ("time", "step", *(f"fields/{n}" for n in NAMES)):
            f[name].resize(3, axis=0)
    data = io.read(tmp_path)
    assert data.step.tolist() == [0, 1] and data.fields["pressure"].shape[0] == 2


def test_incomplete_field_that_is_not_read_does_not_matter(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0, 1))
    with h5py.File(tmp_path / FILE_NAME, "r+") as f:
        f["fields/velocity_1"].resize(1, axis=0)
    assert io.read(tmp_path, fields=["pressure"]).step.tolist() == [0, 1]
    assert io.read(tmp_path).step.tolist() == [0]
    assert io.read(tmp_path, fields=[]).fields == {}


def test_handle_open_in_the_same_process_is_named(minimal_settings, tmp_path):
    # HDF5 shares a file between handles of one process, and refuses to open it
    # without locking next to a handle with locking: the error must say so.
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0,))
    with h5py.File(tmp_path / FILE_NAME, "r"):
        with pytest.raises(OSError, match="open in this process.*close it"):
            HDF5.append(tmp_path, random_state(grid, 1), 1e-3, 1)
        with pytest.raises(OSError, match="open in this process.*close it"):
            io.read(tmp_path)
    assert io.read(tmp_path).step.tolist() == [0]


def test_file_of_another_program_is_named(tmp_path):
    with h5py.File(tmp_path / FILE_NAME, "w") as f:
        f["data"] = np.zeros(3)
    with pytest.raises(ValueError, match="not a crunja snapshot file"):
        io.read(tmp_path)


def test_run_info_takes_numbers_of_any_kind(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    run_info = {"dt": jnp.asarray(1e-5, jnp.float32), "cfl": np.float64(0.5), "n": 3}
    HDF5.create(tmp_path, settings, grid, FIELDS, run_info)
    stored = io.read(tmp_path).run_info
    assert stored == {"dt": float(np.float32(1e-5)), "cfl": 0.5, "n": 3.0}


def test_field_descriptions_are_stored_and_read(minimal_settings, tmp_path):
    settings, grid = setup(minimal_settings)
    fields = (
        FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa", "p'"),
        FieldSpec("velocity_1", (0.5, 0.0, 0.0), "m/s"),  # without a symbol
        *FIELDS[2:],
    )
    write(tmp_path, settings, grid, fields=fields)
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f["fields/pressure"].attrs["symbol"] == "p'"
    data = io.read(tmp_path, fields=["velocity_1", "pressure"], snapshots=[])
    assert data.field_specs == {
        "velocity_1": fields[1],
        "pressure": fields[0],
    }
    assert list(io.read(tmp_path, fields=[]).field_specs) == []


def test_process_that_ends_during_an_append(minimal_settings, tmp_path):
    # The process ends without closing the file, just before the time is written, which
    # completes a snapshot. The fields and the step must have left the process by then:
    # a time that arrives before them would mark an unfinished snapshot as complete.
    settings, grid = setup(minimal_settings)
    write(tmp_path, settings, grid, steps=(0, 20))
    np.savez(tmp_path / "state.npz", **random_state(grid, 5))
    script = (
        "import os, sys, h5py, numpy as np\n"
        "from crunja.io import hdf5\n"
        "resize = h5py.Dataset.resize\n"
        "def end_at_the_time(self, *args, **kwargs):\n"
        "    if self.name == '/time':\n"
        "        os._exit(3)\n"
        "    return resize(self, *args, **kwargs)\n"
        "h5py.Dataset.resize = end_at_the_time\n"
        "state = dict(np.load(sys.argv[1] + '/state.npz'))\n"
        "hdf5.append(sys.argv[1], state, 5e-4, 40)\n"
    )
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=120)
    assert done.returncode == 3
    with h5py.File(tmp_path / FILE_NAME, "r") as f:
        assert f["step"][:].tolist() == [0, 20, 40]
        np.testing.assert_array_equal(
            f["fields/velocity_3"][2], random_state(grid, 5)["velocity_3"]
        )
        assert f["time"].shape == (2,)
    # The unfinished snapshot is left out, and the next append takes its place.
    assert io.read(tmp_path).step.tolist() == [0, 20]
    HDF5.append(tmp_path, random_state(grid, 6), 6e-4, 48)
    data = io.read(tmp_path)
    assert data.step.tolist() == [0, 20, 48]
    np.testing.assert_array_equal(
        data.fields["pressure"][2], random_state(grid, 6)["pressure"]
    )
