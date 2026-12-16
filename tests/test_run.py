"""Runs from settings to the output folder."""

import json
import logging
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import crunja
from crunja import registry
from crunja.io.hdf5 import FILE_NAME
from crunja.settings import SettingsError, load_settings
from crunja.simulation import advance, build, run
from crunja.time.rk4 import rk4_step


@pytest.fixture
def case(minimal_settings, tmp_path):
    """Settings of a short run of a pulse that fits its box, all fields written.

    The second-order stencil and no filter: most tests here compile a time loop, and
    this one compiles fastest.
    """
    s = minimal_settings
    s["discretisation"]["diff"] = "explicit_central_o2"
    del s["filter"]
    s["initial_condition"]["gauss_width"] = 1.5
    s["time"] = {"steps": 10, "cfl": 0.5}
    s["io"].update(directory=str(tmp_path / "out"), snapshot_every=4)
    del s["io"]["fields"]
    return s


def not_finite_from(n, dt, fields=("velocity_2",)):
    """A time stepper whose step ``n`` puts one NaN into each of the ``fields``."""

    def stepper(rhs, state, params, t, step_size):
        state = dict(rk4_step(rhs, state, params, t, step_size))
        bad = jnp.round(t / dt) == n - 1
        for name in fields:
            f = state[name]
            state[name] = f.at[0, 0, 0].set(jnp.where(bad, jnp.nan, f[0, 0, 0]))
        return state

    return stepper


# --- the snapshots --------------------------------------------------------------------


def test_run_writes_expected_snapshots(case, precision):
    case["discretisation"]["precision"] = precision
    folder = run(case)

    assert folder == Path(case["io"]["directory"])
    data = crunja.read(folder)
    sim = build(case)
    # The initial state, every fourth step, and the last step.
    np.testing.assert_array_equal(data.step, [0, 4, 8, 10])
    np.testing.assert_array_equal(data.time, [n * sim.dt for n in (0, 4, 8, 10)])
    assert data.run_info == {"dt": sim.dt, "cfl": sim.cfl}
    assert data.settings == json.loads(json.dumps(sim.settings.resolved))
    # The stored states are those of the time loop.
    state, done = sim.initial_state, 0
    for k, n in enumerate(data.step.tolist()):
        state = advance(sim.step, state, sim.params, done + 1, n - done)
        done = n
        for name, field in state.items():
            assert data.fields[name].dtype == sim.grid.dtype
            np.testing.assert_array_equal(data.fields[name][k], np.asarray(field))


@pytest.mark.parametrize(
    ("n_steps", "every", "steps"),
    [
        (10, 5, [0, 5, 10]),
        (10, 10, [0, 10]),
        (10, 25, [0, 10]),
        (10, None, [0, 10]),
        (3, 1, [0, 1, 2, 3]),
        (1, 4, [0, 1]),
    ],
)
def test_last_step_is_written_once(case, n_steps, every, steps):
    case["time"]["steps"] = n_steps
    if every is None:  # the default: only the initial state and the last step
        del case["io"]["snapshot_every"]
    else:
        case["io"]["snapshot_every"] = every
    assert crunja.read(run(case)).step.tolist() == steps


def test_run_writes_the_selected_fields(case):
    case["io"]["fields"] = ["pressure"]
    assert list(crunja.read(run(case)).fields) == ["pressure"]


def test_run_accepts_file_mapping_and_settings(case, tmp_path, monkeypatch):
    expected = crunja.read(run(case)).fields["pressure"]

    case["io"]["directory"] = "from_settings"  # relative to the working directory
    monkeypatch.chdir(tmp_path)
    assert run(load_settings(case)) == Path("from_settings")
    from_settings = crunja.read(tmp_path / "from_settings").fields["pressure"]
    np.testing.assert_array_equal(from_settings, expected)

    file = tmp_path / "case.toml"
    file.write_text(
        """
        [equations]
        name = "linear_acoustic_p_u"
        [material]
        rho0 = 1.204
        p0 = 101325.0
        gamma = 1.4
        [geometry]
        n = [16, 16, 16]
        x_min = [0.0, 0.0, 0.0]
        x_max = [1.0, 1.0, 1.0]
        [discretisation]
        diff = "explicit_central_o2"
        time = "rk4"
        precision = "single"
        [time]
        steps = 10
        cfl = 0.5
        [initial_condition]
        name = "gauss_pulse"
        gauss_width = 1.5
        [io]
        directory = "from_file"
        snapshot_every = 4
        """
    )
    from_file = crunja.read(run(file)).fields["pressure"]
    np.testing.assert_array_equal(from_file, expected)


def test_run_takes_blocks(case):
    calls = []

    def stepper(rhs, state, params, t, dt):
        calls.append(dt)
        return rk4_step(rhs, state, params, t, dt)

    run(case, time=stepper)
    assert calls
    with pytest.raises(TypeError, match="unknown block keywords: stepper"):
        run(case, stepper=stepper)


def test_run_is_exported():
    assert crunja.run is run


def test_run_logs_its_progress(case, caplog):
    with caplog.at_level(logging.INFO, logger="crunja"):
        run(case)
    messages = [r.getMessage() for r in caplog.records]
    for n in (4, 8, 10):
        assert sum(f"step {n} of 10" in m for m in messages) == 1
    assert not any("replac" in m for m in messages)  # there was no earlier output


def logged_steps(caplog):
    """The step numbers of the progress messages, in their order."""
    messages = [r.getMessage() for r in caplog.records]
    return [int(m.split()[1]) for m in messages if m.startswith("step ")]


def test_progress_does_not_depend_on_the_snapshots(case, caplog):
    expected = crunja.read(run(case))
    caplog.clear()
    case["io"]["progress_every"] = 3
    with caplog.at_level(logging.INFO, logger="crunja"):
        data = crunja.read(run(case))
    # Every third step after a snapshot, and every snapshot.
    assert logged_steps(caplog) == [3, 4, 7, 8, 10]
    # The snapshots are the same as without the shorter blocks.
    np.testing.assert_array_equal(data.step, expected.step)
    np.testing.assert_array_equal(data.time, expected.time)
    for name, field in expected.fields.items():
        np.testing.assert_allclose(
            data.fields[name], field, rtol=0, atol=1e-6 * np.abs(field).max()
        )


def test_progress_is_logged_every_100_steps_by_default(case, caplog):
    case["time"]["steps"] = 250
    del case["io"]["snapshot_every"]  # only the initial state and the last step
    with caplog.at_level(logging.INFO, logger="crunja"):
        data = crunja.read(run(case))
    assert logged_steps(caplog) == [100, 200, 250]
    assert data.step.tolist() == [0, 250]


# --- the output format ----------------------------------------------------------------


def test_unknown_output_format(case):
    case["io"]["format"] = "no_such_format"
    with pytest.raises(SettingsError, match=r"io\.format: .*no_such_format.*hdf5"):
        run(case)


def test_block_that_is_no_output_format(case, monkeypatch):
    monkeypatch.setitem(registry._REGISTRY["io"], "plain", lambda: None)
    case["io"]["format"] = "plain"
    with pytest.raises(SettingsError, match=r"io\.format: .*plain.*OutputFormat"):
        run(case)


def test_run_writes_with_a_registered_format(case, monkeypatch):
    log = []
    fmt = crunja.io.OutputFormat(
        file_name="log.txt",
        create=lambda run_dir, settings, grid, fields, info: log.append("create"),
        append=lambda run_dir, state, t, step: log.append(step),
        read=lambda run_dir, **selection: None,
    )
    monkeypatch.setitem(registry._REGISTRY["io"], "log", fmt)
    case["io"]["format"] = "log"
    run(case)
    assert log == ["create", 0, 4, 8, 10]


# --- output of an earlier run ---------------------------------------------------------


def test_run_replaces_existing_output_by_default(case, caplog):
    del case["io"]["overwrite"]
    folder = run(case)
    (folder / "notes.txt").write_text("keep me")
    case["time"]["steps"] = 6
    with caplog.at_level(logging.INFO, logger="crunja"):
        run(case)
    assert crunja.read(folder).step.tolist() == [0, 4, 6]
    assert (folder / "notes.txt").read_text() == "keep me"
    assert sorted(p.name for p in folder.iterdir()) == ["notes.txt", FILE_NAME]
    assert any("replac" in r.getMessage() for r in caplog.records)


def test_run_refuses_existing_output_when_overwrite_is_false(case):
    case["io"]["overwrite"] = False
    folder = run(case)  # an empty folder is no obstacle
    before = (folder / FILE_NAME).read_bytes()
    case["time"]["steps"] = 6
    with pytest.raises(FileExistsError, match=r"snapshots\.h5.*io\.overwrite"):
        run(case)
    assert (folder / FILE_NAME).read_bytes() == before


def not_finite_at_the_start(grid, equations, params, options):
    state = {f.name: jnp.zeros(grid.n, grid.dtype) for f in equations.fields}
    return state | {"pressure": state["pressure"].at[1, 2, 3].set(jnp.inf)}


@pytest.mark.parametrize(
    ("change", "blocks", "error"),
    [
        ({"discretisation": {"diff": "no_such_stencil"}}, {}, SettingsError),
        ({"io": {"format": "no_such_format"}}, {}, SettingsError),
        ({"io": {"fields": ["density"]}}, {}, SettingsError),
        ({}, {"initial_condition": not_finite_at_the_start}, FloatingPointError),
    ],
    ids=["block", "format", "field", "initial state"],
)
def test_run_that_cannot_start_keeps_existing_output(case, change, blocks, error):
    folder = run(case)
    before = (folder / FILE_NAME).read_bytes()
    for section, entries in change.items():
        case[section].update(entries)
    with pytest.raises(error):
        run(case, **blocks)
    assert (folder / FILE_NAME).read_bytes() == before
    assert [p.name for p in folder.iterdir()] == [FILE_NAME]


# --- values that are not finite -------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_step", "noticed", "names", "kept"),
    [
        # A NaN in the last step of a block is still in its field only; one that arises
        # earlier has spread to every field when the block ends.
        (4, 4, "velocity_2", [0]),
        (10, 10, "velocity_2", [0, 4, 8]),
        (1, 4, "pressure, velocity_1, velocity_2, velocity_3", [0]),
        (5, 8, "pressure, velocity_1, velocity_2, velocity_3", [0, 4]),
    ],
)
def test_run_stops_at_values_that_are_not_finite(case, bad_step, noticed, names, kept):
    stepper = not_finite_from(bad_step, build(case).dt)
    with pytest.raises(
        FloatingPointError,
        match=rf"at step {noticed} in {names};.*after step {kept[-1]},.*time\.cfl",
    ):
        run(case, time=stepper)
    # Only finite snapshots are stored, and the file can be read.
    data = crunja.read(case["io"]["directory"])
    assert data.step.tolist() == kept
    assert all(np.isfinite(f).all() for f in data.fields.values())


def test_values_that_are_not_finite_are_noticed_between_snapshots(case):
    case["time"]["steps"] = 20
    case["io"].update(snapshot_every=8, progress_every=2)
    with pytest.raises(
        FloatingPointError,
        match=r"at step 12 in .*after step 10,.*snapshot kept is that of step 8 ",
    ):
        run(case, time=not_finite_from(11, build(case).dt))
    assert crunja.read(case["io"]["directory"]).step.tolist() == [0, 8]


def test_message_names_the_time_step_if_that_is_set(case):
    dt = build(case).dt
    case["time"] = {"steps": 10, "dt": dt}
    with pytest.raises(FloatingPointError, match=r"time\.dt"):
        run(case, time=not_finite_from(2, dt))


def test_fields_that_are_not_written_are_checked(case):
    case["io"]["fields"] = ["pressure"]
    with pytest.raises(FloatingPointError, match="velocity_2"):
        run(case, time=not_finite_from(8, build(case).dt))


def test_initial_state_that_is_not_finite(case):
    with pytest.raises(FloatingPointError, match="initial state.*pressure"):
        run(case, initial_condition=not_finite_at_the_start)
    assert not Path(case["io"]["directory"]).exists()


def test_run_stops_on_blow_up(case):
    # Without a filter the scheme is stable up to the CFL number 1.030. At 1.05 the run
    # starts with a warning and grows until single precision overflows, before step 700.
    case["discretisation"]["diff"] = "explicit_central_o6"
    case["time"] = {"steps": 2000, "cfl": 1.05}
    case["io"].update(snapshot_every=100, fields=["pressure"])
    with (
        pytest.warns(UserWarning, match="stability limit"),
        pytest.raises(FloatingPointError, match="not finite at step"),
    ):
        run(case)
    data = crunja.read(case["io"]["directory"])
    assert 200 <= data.step[-1] < 2000
    assert np.isfinite(data.fields["pressure"]).all()
