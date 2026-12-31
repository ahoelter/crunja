"""Runs from settings to the output folder."""

import errno
import itertools
import json
import logging
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import crunja
from crunja import registry, simulation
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
    s["discretization"]["diff"] = "explicit_central_o2"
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
    case["discretization"]["precision"] = precision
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
        [discretization]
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


def test_run_writes_with_a_registered_format(case, monkeypatch):
    log = []

    def create(run_dir, settings, grid, fields, info):
        Path(run_dir, "log.txt").write_text("")
        log.append("create")

    fmt = crunja.io.OutputFormat(
        file_name="log.txt",
        create=create,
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
        ({"discretization": {"diff": "no_such_stencil"}}, {}, SettingsError),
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
    case["discretization"]["diff"] = "explicit_central_o6"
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


# --- times in the progress lines ------------------------------------------------------


def run_messages(case, **blocks):
    """Run the case; return the messages it logged."""
    logger = logging.getLogger("crunja")
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        run(case, **blocks)
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)
    return messages


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.0123, "0.0123 s"),
        (8.0, "8 s"),
        (45.0, "45 s"),
        (59.4, "59.4 s"),
        (59.6, "1 min 00 s"),
        (750.0, "12 min 30 s"),
        (3599.7, "1 h 00 min"),
        (3 * 3600 + 5 * 60, "3 h 05 min"),
        (86399.0, "1 d 00 h"),
        (2 * 86400 + 4 * 3600, "2 d 04 h"),
    ],
)
def test_durations_switch_to_minutes_hours_and_days(seconds, text):
    assert simulation._duration(seconds) == text


def test_step_line_shows_the_times():
    # Step 10 of 50 after a block of 10 steps in 2.1 s and 2 s since the first step.
    line = simulation._step_line(10, 50, 2e-5, 10, 2.1, 2.0)
    assert line == "step 10 of 50, t = 0.0002 s, 0.21 s / step, 8 s left"


def test_last_step_line_has_no_time_left():
    line = simulation._step_line(50, 50, 2e-5, 5, 1.0, 10.0)
    assert line == "step 50 of 50, t = 0.001 s, 0.2 s / step"


def test_run_logs_compile_time_stepper_time_step_times_and_total(case):
    messages = run_messages(case)
    compiled = [k for k, m in enumerate(messages) if m.startswith("compiled in ")]
    stepper = [k for k, m in enumerate(messages) if m.startswith("time stepper: ")]
    steps = [k for k, m in enumerate(messages) if m.startswith("step ")]
    assert len(compiled) == len(stepper) == 1
    assert compiled[0] < stepper[0] < steps[0]
    assert messages[-1].startswith("10 steps in ") and messages[-1].endswith(
        " s / step"
    )
    for k in steps:
        assert " s / step" in messages[k]
        assert messages[k].endswith(" left") == (k != steps[-1])


def test_times_of_the_stepper_and_the_whole_run(case, monkeypatch):
    # A clock that is 1 s later at every call. The time stepper is timed over 5 calls;
    # the steps run in three stretches, each of which reads the clock three times.
    clock = itertools.count()
    fake = SimpleNamespace(perf_counter=lambda: float(next(clock)))
    monkeypatch.setattr(simulation, "time", fake)
    messages = run_messages(case)
    assert "time stepper: 0.2 s / call, measured before the first step" in messages
    assert messages[-1] == "10 steps in 10 s, 1 s / step"


def test_run_compiles_every_loop_before_the_first_step(case):
    # 10 steps with a snapshot every 4: blocks of 4, 4 and 2 steps, two loops. The
    # stepper below runs in Python once per trace, so it counts the compilations.
    traces = []

    def stepper(rhs, state, params, t, dt):
        traces.append(1)
        return rk4_step(rhs, state, params, t, dt)

    stepper.imaginary_stability_limit = rk4_step.imaginary_stability_limit
    at_message = []
    logger = logging.getLogger("crunja")
    handler = logging.Handler()
    handler.emit = lambda record: at_message.append((record.getMessage(), len(traces)))
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        run(case, time=stepper)
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)
    compiled = next(n for m, n in at_message if m.startswith("compiled in "))
    assert all(n == compiled for m, n in at_message if m.startswith("step "))
    assert len(traces) == compiled


@pytest.mark.parametrize(
    ("steps", "snapshot_every", "progress_every", "stretches"),
    [
        (10, 4, 100, [(4, True), (4, True), (2, True)]),
        (10, 4, 3, [(3, False), (1, True), (3, False), (1, True), (2, True)]),
        (10, 100, 4, [(4, False), (4, False), (2, True)]),
        (7, 7, 7, [(7, True)]),
    ],
)
def test_stretches_end_at_progress_messages_and_snapshots(
    steps, snapshot_every, progress_every, stretches
):
    io = SimpleNamespace(snapshot_every=snapshot_every, progress_every=progress_every)
    assert list(simulation._stretches(steps, io)) == stretches


def test_stepper_is_timed_without_the_filter(case):
    # The filter counts how often it runs; timing the time stepper runs it never.
    runs = []
    base = registry.get("filter", "explicit_central_o6")

    def counting(options, grid, fill_edge):
        filter_ = base(options, grid, fill_edge)

        def apply(field, axis):
            jax.debug.callback(lambda: runs.append(1))
            return filter_(field, axis)

        return apply

    at_message = []
    logger = logging.getLogger("crunja")
    handler = logging.Handler()

    def emit(record):
        jax.effects_barrier()  # every callback of the work done so far has run
        at_message.append((record.getMessage(), len(runs)))

    handler.emit = emit
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        run(case, filter=counting)
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)
    jax.effects_barrier()
    counts = dict(at_message)
    timed = next(m for m, _ in at_message if m.startswith("time stepper: "))
    compiled = next(m for m, _ in at_message if m.startswith("compiled in "))
    assert counts[timed] == counts[compiled]
    assert len(runs) > counts[timed]  # the steps themselves do filter


@pytest.mark.parametrize(("steps", "calls"), [(3, 3), (10, 5)])
def test_stepper_is_timed_after_a_warm_up_over_at_most_5_steps(case, steps, calls):
    # The time stepper counts how often it runs before the first step: once to warm
    # up, once timed, each over the first min(5, steps) steps.
    runs = []

    def stepper(rhs, state, params, t, dt):
        jax.debug.callback(lambda: runs.append(1))
        return rk4_step(rhs, state, params, t, dt)

    stepper.imaginary_stability_limit = rk4_step.imaginary_stability_limit
    case["time"]["steps"] = steps
    at_message = []
    logger = logging.getLogger("crunja")
    handler = logging.Handler()

    def emit(record):
        jax.effects_barrier()
        at_message.append((record.getMessage(), len(runs)))

    handler.emit = emit
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        run(case, time=stepper)
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)
    counts = dict(at_message)
    timed = next(m for m, _ in at_message if m.startswith("time stepper: "))
    compiled = next(m for m, _ in at_message if m.startswith("compiled in "))
    assert counts[timed] - counts[compiled] == 2 * calls


# --- the output file during a run -----------------------------------------------------


def run_disturbed(case, monkeypatch, step, disturb):
    """Run a case and call ``disturb`` once, right after the snapshot of ``step``."""

    def append(run_dir, state, t, n):
        crunja.io.hdf5.append(run_dir, state, t, n)
        if n == step:
            disturb()

    disturbed = crunja.io.hdf5.HDF5._replace(append=append)
    monkeypatch.setitem(registry._REGISTRY["io"], "disturbed", disturbed)
    first = {**case, "io": {**case["io"], "format": "disturbed"}}
    # Removed again at the end: crunja.read refuses a file that two formats claim.
    try:
        return run(first)
    finally:
        monkeypatch.delitem(registry._REGISTRY["io"], "disturbed")


def messages_before_the_error(caplog, case, error, match):
    """Run a case that must fail; return what was logged until then."""
    caplog.clear()
    with (
        caplog.at_level(logging.INFO, logger="crunja"),
        pytest.raises(error, match=match),
    ):
        run(case)
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("equations: ") for m in messages)  # the summary
    return messages


def second_run(case):
    """Settings of another run in the same folder."""
    return {**case, "time": {"steps": 2, "cfl": 0.25}}


def assert_output_of_the_second_run(case):
    data = crunja.read(case["io"]["directory"])
    assert data.step.tolist() == [0, 2]
    assert data.settings["time"] == {"steps": 2, "cfl": 0.25}
    assert data.run_info["cfl"] == pytest.approx(0.25)


@pytest.mark.parametrize(("replaced", "noticed"), [(0, 4), (4, 8)])
@pytest.mark.parametrize("remove", [False, True], ids=["replaced", "made anew"])
def test_run_stops_when_another_run_took_its_output(
    case, monkeypatch, replaced, noticed, remove
):
    # The second run starts and ends between two snapshots of the first one. If the
    # folder was removed before, its file may get the inode number of the old one.
    folder = Path(case["io"]["directory"])

    def disturb():
        if remove:
            shutil.rmtree(folder)
        run(second_run(case))

    with pytest.raises(
        simulation.OutputReplacedError,
        match=rf"snapshots\.h5.*another run.*after step {noticed}\.",
    ):
        run_disturbed(case, monkeypatch, replaced, disturb)
    assert_output_of_the_second_run(case)


def test_run_that_moves_its_file_last_keeps_the_output(case, monkeypatch):
    # Both runs replace an earlier output. The first one moves its file into place after
    # the second one has ended, so the output is that of the first run alone.
    run(case)
    folder = run_disturbed(case, monkeypatch, 0, lambda: run(second_run(case)))
    data = crunja.read(folder)
    assert data.step.tolist() == [0, 4, 8, 10]
    assert data.settings["time"] == {"steps": 10, "cfl": 0.5}


def test_run_stops_when_its_output_was_removed(case, monkeypatch):
    # Noticed after the next stretch of steps, not only at the next snapshot.
    case["io"].update(snapshot_every=8, progress_every=2)
    file = Path(case["io"]["directory"]) / FILE_NAME
    with pytest.raises(
        simulation.OutputReplacedError, match=r"was removed.*after step 2\."
    ):
        run_disturbed(case, monkeypatch, 0, file.unlink)
    assert not file.exists()


def test_first_snapshot_without_space_leaves_no_file(case, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(SettingsError, match=r"^io\.directory: .*free disk space"):
        run(case)
    assert list(Path(case["io"]["directory"]).iterdir()) == []


def test_run_stops_when_a_snapshot_cannot_be_written(case, monkeypatch):
    def append(run_dir, state, t, n):
        if n == 8:
            raise OSError("not enough\nfree disk space")
        crunja.io.hdf5.append(run_dir, state, t, n)

    full = crunja.io.hdf5.HDF5._replace(append=append)
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", full)
    with pytest.raises(
        simulation.OutputWriteError,
        match=r"snapshot of step 8 .*not enough free disk space.* step 4$",
    ) as error:
        run(case)
    folder = case["io"]["directory"]
    assert repr(folder) in str(error.value)
    assert crunja.read(folder).step.tolist() == [0, 4]


def test_output_can_be_read_during_a_run(case, monkeypatch):
    folder = Path(case["io"]["directory"])
    seen = []

    def read_and_keep_open():
        seen.append(crunja.io.hdf5.read(folder))
        seen.append((folder / FILE_NAME).open("rb"))

    try:
        run_disturbed(case, monkeypatch, 4, read_and_keep_open)
    finally:
        for handle in seen[1:]:
            handle.close()
    assert seen[0].step.tolist() == [0, 4]
    assert crunja.read(folder).step.tolist() == [0, 4, 8, 10]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
def test_run_leaves_no_file_open(case, monkeypatch):
    file = Path(case["io"]["directory"]) / FILE_NAME

    def open_files():
        links = [os.path.realpath(link) for link in Path("/proc/self/fd").iterdir()]
        return [link for link in links if link.startswith(str(file))]

    during = []
    run_disturbed(case, monkeypatch, 4, lambda: during.extend(open_files()))
    assert during == [str(file)]
    assert open_files() == []
    with pytest.raises(simulation.OutputReplacedError):
        run_disturbed(case, monkeypatch, 4, file.unlink)
    assert open_files() == []


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
@pytest.mark.parametrize("earlier_output", [False, True])
def test_output_that_cannot_be_started_leaves_no_file_open(
    case, monkeypatch, earlier_output
):
    folder = Path(case["io"]["directory"])
    if earlier_output:
        run(case)

    def fail(*args):
        raise MemoryError

    fmt = registry.get("io", "hdf5")
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", fmt._replace(append=fail))
    with pytest.raises(MemoryError):
        run(case)
    links = [os.path.realpath(link) for link in Path("/proc/self/fd").iterdir()]
    assert [link for link in links if link.startswith(str(folder))] == []


def test_output_made_while_the_run_was_compiled_is_not_overwritten(case, monkeypatch):
    case["io"]["overwrite"] = False
    start_output = simulation._start_output

    def second_run_first(*args):
        monkeypatch.setattr(simulation, "_start_output", start_output)
        run(second_run(case))
        return start_output(*args)

    monkeypatch.setattr(simulation, "_start_output", second_run_first)
    with pytest.raises(simulation.OutputExistsError, match=r"io\.overwrite is false"):
        run(case)
    assert_output_of_the_second_run(case)


@pytest.mark.parametrize("overwrite", [False, True])
def test_two_runs_that_make_their_output_at_the_same_time(case, monkeypatch, overwrite):
    # The second run makes the file after the first one has seen that there is none.
    case["io"]["overwrite"] = overwrite
    hdf5 = crunja.io.hdf5.HDF5

    def create(*args):
        monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", hdf5)
        run(second_run(case))
        hdf5.create(*args)

    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", hdf5._replace(create=create))
    with pytest.raises(simulation.OutputExistsError, match="another run"):
        run(case)
    assert_output_of_the_second_run(case)


@pytest.mark.parametrize("phase", ["compiling", "timing"])
def test_failure_before_the_first_step_keeps_existing_output(case, monkeypatch, phase):
    folder = run(case)
    before = (folder / FILE_NAME).read_bytes()

    def fail(*args):
        raise MemoryError(f"while {phase}")

    if phase == "compiling":
        monkeypatch.setattr(simulation, "_compiled_loop", fail)
    else:
        monkeypatch.setattr(jax, "block_until_ready", fail)
    with pytest.raises(MemoryError, match=f"while {phase}"):
        run(case)
    assert (folder / FILE_NAME).read_bytes() == before
    assert [p.name for p in folder.iterdir()] == [FILE_NAME]


def test_failure_at_the_first_snapshot_keeps_existing_output(case, monkeypatch):
    folder = run(case)
    before = (folder / FILE_NAME).read_bytes()

    def append(*args):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    full = crunja.io.hdf5.HDF5._replace(append=append)
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", full)
    with pytest.raises(SettingsError, match=r"^io\.directory: .*No space left"):
        run(case)
    assert (folder / FILE_NAME).read_bytes() == before
    assert [p.name for p in folder.iterdir()] == [FILE_NAME]


def test_existing_output_is_refused_before_compiling(case, caplog):
    case["io"]["overwrite"] = False
    run(case)
    messages = messages_before_the_error(caplog, case, FileExistsError, "overwrite")
    assert not any("compiled" in m for m in messages)


def test_unknown_field_is_refused_before_compiling(case, caplog):
    case["io"]["fields"] = ["pressure", "density"]
    messages = messages_before_the_error(
        caplog, case, SettingsError, r"^io\.fields: .*'density'.*pressure, velocity_1"
    )
    assert not any("compiled" in m for m in messages)
    assert not Path(case["io"]["directory"]).exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("mode", [0o000, 0o500], ids=["no access", "read only"])
def test_folder_without_permission_is_refused_before_compiling(
    case, caplog, mode, overwrite
):
    case["io"]["overwrite"] = overwrite
    folder = Path(case["io"]["directory"])
    folder.mkdir()
    folder.chmod(mode)
    try:
        messages = messages_before_the_error(
            caplog, case, SettingsError, r"^io\.directory: .*Permission denied$"
        )
    finally:
        folder.chmod(0o700)
    assert not any("compiled" in m for m in messages)


def test_home_folder_in_the_output_folder(case, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    case["io"]["directory"] = "~/results"
    folder = run(case)
    assert folder == tmp_path / "home" / "results"
    data = crunja.read(folder)
    assert data.settings["io"]["directory"] == "~/results"  # stored as written
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize("path", ["file", "file/out"])
def test_output_folder_that_cannot_be_made(case, tmp_path, path):
    (tmp_path / "file").write_text("no folder")
    case["io"]["directory"] = str(tmp_path / path)
    with pytest.raises(SettingsError, match=r"^io\.directory: .*file"):
        run(case)
    assert (tmp_path / "file").read_text() == "no folder"


def test_output_that_cannot_be_started(case, monkeypatch):
    def create(*args):
        raise PermissionError(13, "Permission denied")

    full = crunja.io.hdf5.HDF5._replace(create=create)
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", full)
    with pytest.raises(SettingsError, match=r"^io\.directory: .*Permission denied"):
        run(case)


def test_initial_state_is_released_during_the_run(case, monkeypatch):
    # A run holds one state between two stretches of steps, not also the first one.
    case["geometry"]["n"] = [16, 17, 18]  # a shape no other test uses
    held = []
    check = simulation._not_finite

    def count(state):
        held.append(sum(a.shape == (16, 17, 18) for a in jax.live_arrays()))
        return check(state)

    monkeypatch.setattr(simulation, "_not_finite", count)
    run(case)
    assert len(held) == 4  # the initial state and three stretches
    assert held[1:] == [4, 4, 4]
