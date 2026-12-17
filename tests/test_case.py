"""The case folder named in the settings: ``[case] folder``."""

import io
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest

import crunja
from crunja import registry
from crunja.cli import main
from crunja.settings import SettingsError, load_settings
from crunja.simulation import build, run

# A case file with one initial condition: the same pressure everywhere.
BLOCK = """
import crunja
from crunja.state import zeros_state


@crunja.register("initial_condition", "{name}")
def uniform(grid, equations, params, options):
    state = zeros_state(grid, equations.fields)
    state["pressure"] = state["pressure"] + {level}
    return state
"""

# A case file that writes its name into the list of loaded files when it is run.
TRACE = "import sys\nsys.loaded_case_files.append(__file__)\n"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty case folder; the blocks registered from it are gone after the test."""
    blocks = {kind: dict(named) for kind, named in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", blocks)
    monkeypatch.setattr(sys, "loaded_case_files", [], raising=False)
    folder = tmp_path / "usr" / "gauss_test"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def settings(minimal_settings, folder, tmp_path):
    """Settings of a short run that names the case folder and its block ``mine``."""
    s = minimal_settings
    s["case"] = {"folder": str(folder)}
    s["discretisation"]["diff"] = "explicit_central_o2"
    del s["filter"]
    s["initial_condition"] = {"name": "mine"}
    s["time"] = {"steps": 2, "cfl": 0.5}
    s["io"] = {"directory": str(tmp_path / "out")}
    return s


def loaded():
    """Return the names of the case files run so far, in this order."""
    return [os.path.basename(file) for file in sys.loaded_case_files]


# --- blocks of a case -----------------------------------------------------------------


def test_build_finds_a_block_of_the_case(folder, settings):
    (folder / "pulse.py").write_text(BLOCK.format(name="mine", level=3.0))
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 3.0)


def test_run_stores_the_entry_and_can_be_repeated_from_it(folder, settings):
    (folder / "pulse.py").write_text(BLOCK.format(name="mine", level=3.0))
    stored = crunja.read(run(settings)).settings
    assert stored["case"] == {"folder": str(folder)}
    np.testing.assert_array_equal(build(stored).initial_state["pressure"], 3.0)


def test_command_runs_a_case_from_a_work_directory(folder, tmp_path):
    # In its own process, as a user starts it; the case makes an array when it is
    # loaded, which is double only if the precision was applied before.
    (folder / "pulse.py").write_text(
        BLOCK.format(name="mine", level="LEVEL")
        + "\nimport jax.numpy as jnp\nLEVEL = jnp.asarray(0.1)\n"
        + 'assert LEVEL.dtype == "float64"\n'
    )
    work = tmp_path / "work"
    work.mkdir()
    (work / "settings.toml").write_text("""
[case]
folder = "~/usr/gauss_test"
[equations]
name = "linear_acoustic_p_u"
[geometry]
n = [16, 16, 16]
x_min = [0.0, 0.0, 0.0]
x_max = [1.0, 1.0, 1.0]
[discretisation]
diff = "explicit_central_o2"
time = "rk4"
precision = "double"
[time]
steps = 2
cfl = 0.5
[initial_condition]
name = "mine"
""")
    env = {**os.environ, "HOME": str(tmp_path), "JAX_ENABLE_X64": "0"}
    command = [sys.executable, "-m", "crunja", "run"]
    done = subprocess.run(
        command, cwd=work, env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    result = crunja.read(work / "output")
    np.testing.assert_array_equal(result.fields["pressure"][0], 0.1)
    assert result.settings["case"] == {"folder": "~/usr/gauss_test"}


def test_case_can_replace_a_built_in_block(folder, settings):
    text = BLOCK.format(name="gauss_pulse", level=3.0)
    (folder / "pulse.py").write_text(
        text.replace('"gauss_pulse")', '"gauss_pulse", overwrite=True)')
    )
    settings["initial_condition"] = {"name": "gauss_pulse"}
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 3.0)


# --- which files are loaded -----------------------------------------------------------


def test_all_python_files_in_alphabetical_order(folder, settings):
    (folder / "b_pulse.py").write_text(TRACE + BLOCK.format(name="mine", level=3.0))
    for name in ("c.py", "a.py", "my-plot.py", "2d.py"):
        (folder / name).write_text(TRACE)
    (folder / "notes.txt").write_text("not Python")
    (folder / ".hidden.py").write_text("not Python")
    (folder / "folder.py").mkdir()
    (folder / "old").mkdir()
    (folder / "old" / "pulse.py").write_text(TRACE)
    build(settings)
    assert loaded() == ["2d.py", "a.py", "b_pulse.py", "c.py", "my-plot.py"]


def test_case_is_loaded_once(folder, settings, tmp_path):
    (folder / "pulse.py").write_text(TRACE + BLOCK.format(name="mine", level=3.0))
    link = tmp_path / "link"
    link.symlink_to(folder)
    build(settings)
    build(settings)
    settings["case"] = {"folder": str(link)}  # the same folder under another path
    build(settings)
    assert loaded() == ["pulse.py"]


def test_file_added_later_is_loaded_by_the_next_build(folder, settings, monkeypatch):
    # Without __pycache__, which would change the time stamp of the folder as well.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    (folder / "pulse.py").write_text(TRACE + BLOCK.format(name="mine", level=3.0))
    build(settings)
    times = folder.stat()
    (folder / "source.py").write_text(TRACE)
    # As if it was added so soon that the time stamp of the folder did not change.
    os.utime(folder, ns=(times.st_atime_ns, times.st_mtime_ns))
    build(settings)
    assert loaded() == ["pulse.py", "source.py"]


def test_two_cases_with_the_same_file_names(folder, settings, tmp_path):
    other = tmp_path / "usr2" / folder.name
    other.mkdir(parents=True)
    (folder / "pulse.py").write_text(BLOCK.format(name="mine", level=3.0))
    (other / "pulse.py").write_text(BLOCK.format(name="other", level=4.0))
    build(settings)
    settings["case"] = {"folder": str(other)}
    settings["initial_condition"] = {"name": "other"}
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 4.0)


def test_case_files_do_not_hide_modules_of_python(folder, settings):
    (folder / "io.py").write_text(TRACE + BLOCK.format(name="mine", level=3.0))
    (folder / "random.py").write_text(TRACE)
    (folder / "z.py").write_text("import random\nassert random.random() < 1\n")
    path = list(sys.path)
    build(settings)
    assert loaded() == ["io.py", "random.py"]
    assert sys.modules["io"] is io and sys.path == path


def test_case_files_import_each_other(folder, settings):
    (folder / "a_pulse.py").write_text(
        "from .levels import LEVEL\nfrom . import levels\n"
        + BLOCK.format(name="mine", level="LEVEL + levels.LEVEL")
    )
    (folder / "levels.py").write_text(TRACE + "LEVEL = 2.0\n")
    (folder / "__init__.py").write_text(TRACE)
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 4.0)
    assert loaded() == ["__init__.py", "levels.py"]


def test_guarded_script_does_nothing(folder, settings):
    (folder / "pulse.py").write_text(BLOCK.format(name="mine", level=3.0))
    (folder / "plot.py").write_text(
        'if __name__ == "__main__":\n    raise RuntimeError("the script was run")\n'
    )
    build(settings)


# --- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["usr/gauss_test", "./gauss_test", "$HOME/gauss_test"])
def test_relative_path_is_refused(settings, path):
    settings["case"] = {"folder": path}
    with pytest.raises(SettingsError, match=r"^case\.folder: .*absolute path.*~"):
        build(settings)


def test_folder_that_does_not_exist_is_refused(folder, settings):
    settings["case"] = {"folder": str(folder / "missing")}
    with pytest.raises(SettingsError, match=r"^case\.folder: .*missing.* not a folder"):
        build(settings)


def test_file_instead_of_a_folder_is_refused(folder, settings):
    (folder / "pulse.py").write_text(BLOCK.format(name="mine", level=3.0))
    settings["case"] = {"folder": str(folder / "pulse.py")}
    with pytest.raises(SettingsError, match=r"^case\.folder: .*pulse\.py.* not a fold"):
        build(settings)


def test_folder_without_python_files_is_refused(folder, settings):
    (folder / "notes.txt").write_text("not Python")
    with pytest.raises(SettingsError, match=r"^case\.folder: .*no Python files"):
        build(settings)


def test_file_name_with_a_dot_is_refused(folder, settings):
    (folder / "pulse.old.py").write_text(TRACE)
    with pytest.raises(SettingsError, match=r"^case\.folder: .*pulse\.old\.py"):
        build(settings)
    assert loaded() == []


@pytest.mark.parametrize(
    ("text", "error"),
    [("1 / 0\n", ZeroDivisionError), ("def broken(:\n", SyntaxError)],
)
def test_error_in_a_case_file_names_the_file(folder, settings, text, error):
    file = folder / "pulse.py"
    file.write_text(text)
    with pytest.raises(error) as caught:
        build(settings)
    assert str(file) in "".join(traceback.format_exception(caught.value))


def test_case_can_be_loaded_after_an_error_was_corrected(folder, settings):
    # strength.py comes after pulse.py, which imports it: the old one must not stay.
    (folder / "strength.py").write_text(TRACE + "LEVEL = 3.0\n")
    block = "from . import strength\n" + BLOCK.format(name="mine", level="LEVEL")
    (folder / "pulse.py").write_text(block + "LEVEL = 1 / 0\n")
    for _ in range(2):  # the same error again, not "already registered"
        with pytest.raises(ZeroDivisionError):
            build(settings)
    assert "mine" not in registry.available("initial_condition")

    (folder / "strength.py").write_text(TRACE + "LEVEL = 3.0 + 1.0\n")
    (folder / "pulse.py").write_text(block + "LEVEL = strength.LEVEL\n")
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 4.0)
    assert loaded() == ["strength.py"] * 3


def test_error_in_a_file_added_later_keeps_the_case(folder, settings):
    (folder / "pulse.py").write_text(TRACE + BLOCK.format(name="mine", level=3.0))
    build(settings)
    (folder / "source.py").write_text("1 / 0\n")
    with pytest.raises(ZeroDivisionError):
        build(settings)
    (folder / "source.py").unlink()
    np.testing.assert_array_equal(build(settings).initial_state["pressure"], 3.0)
    assert loaded() == ["pulse.py"]


def test_folder_that_cannot_be_read_is_refused(settings, monkeypatch):
    def refuse(path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", refuse)
    with pytest.raises(SettingsError, match=r"^case\.folder: .*: Permission denied$"):
        build(settings)


def test_case_file_that_ends_python_is_an_error(folder, settings):
    # Otherwise the command would end with exit code 0 and without a run.
    (folder / "script.py").write_text("import sys\nsys.exit()\n")
    with pytest.raises(RuntimeError, match=r"script\.py.*__main__"):
        build(settings)


def test_command_shows_a_wrong_folder_as_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "settings.toml").write_text("""
case = { folder = "gauss_test" }
equations = { name = "linear_acoustic_p_u" }
geometry = { n = [16, 16, 16], x_min = [0, 0, 0], x_max = [1, 1, 1] }
discretisation = { diff = "explicit_central_o2", time = "rk4" }
time = { steps = 2, cfl = 0.5 }
initial_condition = { name = "gauss_pulse" }
""")
    assert main(["run"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: case.folder: ") and err.count("\n") == 1


# --- the section ----------------------------------------------------------------------


def test_section_is_optional(minimal_settings):
    settings = load_settings(minimal_settings)
    assert settings.case_folder is None
    assert "case" not in settings.resolved


def test_entry_is_kept_as_written(minimal_settings):
    # Loading needs no folder, so settings stored on another machine can be read.
    minimal_settings["case"] = {"folder": "~/no/such/folder"}
    settings = load_settings(minimal_settings)
    assert settings.case_folder == "~/no/such/folder"
    assert settings.resolved["case"] == {"folder": "~/no/such/folder"}
    assert load_settings(settings.resolved) == settings


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({}, "case.folder: required key is missing"),
        ({"folder": ""}, "case.folder: must be a non-empty string"),
        ({"folder": ["/a", "/b"]}, "case.folder: must be a non-empty string"),
        ({"folder": "/a", "name": "b"}, "case.name: unknown key; known keys: folder"),
        ("/a", "case: must be a table"),
    ],
)
def test_wrong_section(minimal_settings, section, message):
    minimal_settings["case"] = section
    with pytest.raises(SettingsError) as error:
        load_settings(minimal_settings)
    assert str(error.value).startswith(message)
