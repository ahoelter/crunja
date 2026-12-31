"""The command ``crunja run settings.toml``."""

import io
import logging
import os
import shutil
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import crunja
from crunja import registry
from crunja.cli import main
from crunja.cli.banner import banner
from crunja.state import zeros_state

SETTINGS = """
[equations]
name = "linear_acoustic_p_u"
[geometry]
n = [16, 16, 16]
x_min = [0.0, 0.0, 0.0]
x_max = [1.0, 1.0, 1.0]
[discretization]
diff = "explicit_central_o2"
time = "rk4"
[time]
steps = 4
cfl = 0.5
[initial_condition]
name = "gauss_pulse"
gauss_width = 1.5
[io]
directory = "out"
snapshot_every = 2
"""


@pytest.fixture(autouse=True, scope="module")
def started_backend():
    """Start JAX first: what it writes then is not output of the command."""
    jax.devices()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Write a settings file into the work directory; return a function to edit it."""
    monkeypatch.chdir(tmp_path)
    file = Path("settings.toml")
    file.write_text(SETTINGS)

    def replace(old, new):
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new))

    return replace


def use(monkeypatch, settings, block):
    """Register an initial condition as ``mine`` and name it in the settings."""
    monkeypatch.setitem(registry._REGISTRY["initial_condition"], "mine", block)
    settings('name = "gauss_pulse"\ngauss_width = 1.5', 'name = "mine"')


# --- a complete run -------------------------------------------------------------------


def test_command_writes_the_same_output_as_run(settings):
    assert main(["run", "settings.toml"]) == 0
    from_command = crunja.read("out")
    settings('"out"', '"from_python"')
    from_python = crunja.read(crunja.run("settings.toml"))
    np.testing.assert_array_equal(from_command.step, [0, 2, 4])
    np.testing.assert_array_equal(from_command.step, from_python.step)
    for name, field in from_python.fields.items():
        np.testing.assert_array_equal(from_command.fields[name], field)


def test_command_shows_the_run(settings, capsys):
    main(["run", "settings.toml"])
    out, err = capsys.readouterr()
    assert err == ""
    assert out.startswith(banner(sys.stdout.encoding) + "\n")
    lines = out.removeprefix(banner(sys.stdout.encoding)).split("\n")[1:-1]
    # The key lines in their order; further lines may stand between them.
    keys = [
        "device: ",
        "CFL number 0.5 ",
        "compiled in ",
        "time stepper: ",
        "step 2 of 4, ",
        "step 4 of 4, ",
        "4 steps in ",
        "output: out",
    ]
    found = [[line.startswith(key) for line in lines].index(True) for key in keys]
    assert found == sorted(found)
    assert lines[-1] == "output: out"


def test_settings_file_is_settings_toml_by_default(settings, capsys):
    Path("other.toml").write_text(SETTINGS.replace('"out"', '"other"'))
    assert main(["run"]) == 0
    assert Path("out").exists() and not Path("other").exists()
    assert main(["run", "other.toml"]) == 0
    assert Path("other").exists()

    Path("settings.toml").unlink()
    capsys.readouterr()
    assert main(["run"]) == 2
    assert "settings file 'settings.toml'" in capsys.readouterr().err


def test_run_from_python_shows_nothing(settings, capsys):
    crunja.run("settings.toml")
    assert capsys.readouterr() == ("", "")


def test_command_leaves_logging_and_warnings_as_they_were(settings, monkeypatch):
    logger = logging.getLogger("crunja")
    # Set here, so that an earlier test that left them changed does not matter.
    monkeypatch.setattr(logger, "level", logging.ERROR)
    monkeypatch.setattr(logger, "propagate", True)
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)

    def state():
        return (
            logger.level,
            logger.propagate,
            list(logger.handlers),
            warnings.showwarning,
            sys.stdout.errors,
        )

    before = state()
    main(["run", "settings.toml"])
    settings("cfl = 0.5", "cfl = 50.0")
    main(["run", "settings.toml"])
    assert state() == before


def test_messages_are_shown_once_if_logging_is_configured(settings, capsys):
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        main(["run", "settings.toml"])
    finally:
        root.removeHandler(handler)
    out, err = capsys.readouterr()
    assert out.count("step 2 of 4") == 1 and "step" not in err


@pytest.mark.parametrize(
    ("platform", "line"), [("cpu", "device: cpu\n"), ("gpu", "device: gpu 3\n")]
)
def test_command_names_the_device(settings, capsys, monkeypatch, platform, line):
    used = SimpleNamespace(platform=platform, id=3)
    unused = SimpleNamespace(platform="gpu", id=4)
    monkeypatch.setattr(jax, "local_devices", lambda: [used, unused])
    monkeypatch.setattr("crunja.cli.run.run", lambda settings: Path("out"))
    assert main(["run", "settings.toml"]) == 0
    assert line in capsys.readouterr().out


def test_warning_is_one_line(settings, capsys):
    # 16^3 points with a pulse of 10 spacings: it does not fit the box.
    settings("gauss_width = 1.5\n", "")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        assert main(["run", "settings.toml"]) == 0
    err = capsys.readouterr().err
    assert err.startswith("warning: the Gaussian pulse does not fit the box")
    assert err.count("\n") == 1 and ".py" not in err


# --- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("steps = 4", "steps = 0"), "error: time.steps: "),
        (("[time]", "[time"), "error: settings.toml: "),
        (('"rk4"', '"rk5"'), "error: discretization.time: no time block named 'rk5'"),
        (("cfl = 0.5", "cfl = 5.0"), "error: time.cfl: "),
        (('"out"', '"out"\nformat = "text"'), "error: io.format: "),
    ],
)
def test_wrong_settings_give_one_line_and_exit_code_2(
    settings, capsys, change, message
):
    settings(*change)
    assert main(["run", "settings.toml"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(message) and err.count("\n") == 1
    assert not Path("out").exists()


@pytest.mark.parametrize(
    ("file", "reason"),
    [("missing.toml", "No such file or directory"), (".", "Is a directory")],
)
def test_settings_file_that_cannot_be_read(settings, capsys, file, reason):
    assert main(["run", file]) == 2
    out, err = capsys.readouterr()
    assert out == ""  # no banner for a run that does not start
    assert err == f"error: cannot read the settings file {file!r}: {reason}\n"


def test_run_that_stops_gives_one_line_and_exit_code_1(settings, capsys):
    # Unstable without a filter at 102 % of the stability limit: stops at NaN.
    settings("explicit_central_o2", "explicit_central_o6")
    settings("steps = 4\ncfl = 0.5", "steps = 2000\ncfl = 1.05")
    settings("snapshot_every = 2", "snapshot_every = 100")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        assert main(["run", "settings.toml"]) == 1
    warning, error = capsys.readouterr().err.splitlines()
    assert warning.startswith("warning: the run is at the stability limit")
    assert error.startswith("error: values are not finite at step ")
    assert crunja.read("out").step[-1] >= 100


def test_existing_output_is_kept_with_exit_code_1(settings, capsys):
    settings('"out"', '"out"\noverwrite = false')
    assert main(["run", "settings.toml"]) == 0
    capsys.readouterr()
    assert main(["run", "settings.toml"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "io.overwrite" in err and err.count("\n") == 1


@pytest.mark.parametrize(
    "error", [FileNotFoundError, FileExistsError, FloatingPointError, RuntimeError]
)
def test_error_in_a_block_is_shown_in_full(settings, monkeypatch, error):
    # Also the types of error with which a run stops.
    def broken(grid, equations, params, options):
        raise error("in the case")

    use(monkeypatch, settings, broken)
    with pytest.raises(error, match="in the case"):
        main(["run", "settings.toml"])


def test_value_error_of_a_block_is_shown_in_full(settings, monkeypatch):
    def incomplete(grid, equations, params, options):
        return dict(list(zeros_state(grid, equations.fields).items())[:1])

    use(monkeypatch, settings, incomplete)
    with pytest.raises(ValueError, match="initial condition"):
        main(["run", "settings.toml"])


# --- the command line -----------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["start", "settings.toml"],
        ["run", "settings.toml", "--steps", "3"],
        ["run", "settings.toml", "other.toml"],
    ],
)
def test_wrong_command_line(settings, capsys, arguments):
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2
    assert "usage: crunja" in capsys.readouterr().err
    assert not Path("out").exists()


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"crunja {crunja.__version__}\n"


def test_installed_command_and_module():
    script = shutil.which("crunja", path=str(Path(sys.executable).parent))
    assert script is not None
    for command in ([script], [sys.executable, "-m", "crunja"]):
        out = subprocess.run(
            [*command, "--version"], capture_output=True, text=True, check=True
        )
        assert out.stdout == f"crunja {crunja.__version__}\n"


def test_process_returns_the_exit_code(settings):
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    command = [sys.executable, "-m", "crunja", "run", "settings.toml"]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.isascii() and done.stdout.startswith(banner("ascii"))
    assert "step 4 of 4" in done.stdout

    settings("steps = 4", "steps = 0")
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode == 2 and done.stdout == ""
    assert done.stderr.startswith("error: time.steps: ")


# --- the banner -----------------------------------------------------------------------


def test_banner_uses_blocks_where_the_output_can_show_them():
    assert "█" in banner("utf-8") and "#" not in banner("utf-8")
    for encoding in ("ascii", "latin-1", None, "no such encoding"):
        text = banner(encoding)
        assert text.isascii() and "#####" in text
    for encoding in ("utf-8", "ascii"):
        text = banner(encoding)
        assert f"version {crunja.__version__}" in text
        assert r"\___/_/|_|\____/_/|_/ \___/_/ |_|" in text
        assert max(map(len, text.splitlines())) <= 79
        assert all(line == line.rstrip() for line in text.splitlines())


def test_output_that_cannot_show_every_character(settings, monkeypatch):
    settings('"out"', '"größe"')
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    assert main(["run", "settings.toml"]) == 0
    assert main(["run", "settings.toml"]) == 0  # names the folder it replaces
    sys.stdout.flush()
    text = raw.getvalue().decode("ascii")
    assert text.startswith(banner("ascii"))
    assert text.count(r"output: gr\xf6\xdfe") == 2
    assert r"earlier run, gr\xf6\xdfe" in text


# --- the summary ----------------------------------------------------------------------


def test_command_names_date_host_and_settings_file(settings, capsys, monkeypatch):
    monkeypatch.setattr("platform.node", lambda: "a-host")
    monkeypatch.setattr("crunja.cli.run.run", lambda settings: Path("out"))
    before = datetime.now().replace(microsecond=0)
    assert main(["run", "settings.toml"]) == 0
    lines = capsys.readouterr().out.split("\n")
    date = next(line for line in lines if line.startswith("date: "))
    text, host = date.removeprefix("date: ").split(", host: ")
    assert host == "a-host"
    assert before <= datetime.fromisoformat(text) <= datetime.now()
    assert f"settings: {Path.cwd() / 'settings.toml'}" in lines


def test_command_shows_the_summary_before_the_first_step(settings, capsys):
    assert main(["run", "settings.toml"]) == 0
    lines = capsys.readouterr().out.split("\n")
    names = [line.split(": ")[0] for line in lines]
    first = next(k for k, line in enumerate(lines) if line.startswith("step "))
    for section in ("equations", "geometry", "discretization", "filter", "time", "io"):
        assert names.index(section) < first


def test_settings_file_name_the_output_cannot_show(settings, monkeypatch):
    Path("settings.toml").rename("m\u00fcller_\u6ce2.toml")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    monkeypatch.setattr("crunja.cli.run.run", lambda settings: Path("out"))
    assert main(["run", "m\u00fcller_\u6ce2.toml"]) == 0
    sys.stdout.flush()
    assert "m\\xfcller_\\u6ce2.toml" in raw.getvalue().decode("ascii")


def test_output_folder_that_cannot_be_made_gives_one_line(settings, capsys):
    Path("file").write_text("no folder")
    settings('"out"', '"file/out"')
    assert main(["run", "settings.toml"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: io.directory: ") and err.count("\n") == 1


def test_missing_option_gives_one_line(settings, monkeypatch, capsys):
    def block(grid, equations, params, options):
        options["radius"]

    use(monkeypatch, settings, block)
    assert main(["run", "settings.toml"]) == 2
    err = capsys.readouterr().err
    assert err == "error: initial_condition.radius: required key is missing\n"


def test_replaced_output_gives_one_line_and_exit_code_1(settings, monkeypatch, capsys):
    from crunja.io import hdf5

    def append(run_dir, state, t, n):
        hdf5.append(run_dir, state, t, n)
        if n == 2:
            (Path(run_dir) / hdf5.FILE_NAME).unlink()

    fmt = hdf5.HDF5._replace(append=append)
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", fmt)
    assert main(["run", "settings.toml"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "removed" in err and err.count("\n") == 1


def test_full_disk_gives_one_line_and_exit_code_1(settings, monkeypatch, capsys):
    from crunja.io import hdf5

    def append(run_dir, state, t, n):
        if n == 2:
            monkeypatch.setattr(
                shutil, "disk_usage", lambda path: SimpleNamespace(free=0)
            )
        hdf5.append(run_dir, state, t, n)

    fmt = hdf5.HDF5._replace(append=append)
    monkeypatch.setitem(registry._REGISTRY["io"], "hdf5", fmt)
    assert main(["run", "settings.toml"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "free disk space" in err
    assert err.count("\n") == 1
    assert crunja.read("out").step.tolist() == [0]
