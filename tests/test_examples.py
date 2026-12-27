"""The examples in ``usr/example`` and the timing script in ``benchmarks``."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import crunja
from crunja import registry
from crunja.cli import main
from crunja.settings import load_settings
from crunja.simulation import build

REPOSITORY = Path(__file__).resolve().parents[1]
EXAMPLES = REPOSITORY / "usr" / "example"
GAUSS = "gauss_pulse_periodic"
TWO = "two_pulses_periodic"


@pytest.fixture
def blocks(monkeypatch):
    """The blocks registered by a case are gone after the test."""
    copy = {kind: dict(named) for kind, named in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", copy)


def small(example, tmp_path):
    """Copy an example and make its run small; return the settings file of the copy.

    Each test gets a copy of its own: a case folder is loaded once per process, so
    its blocks would be missing from the registry of the next test.
    """
    file = copy_example(example, tmp_path)
    changes = [
        ("n = [100, 100, 100]", "n = [32, 32, 32]"),
        ("steps = 50", "steps = 4"),
        ("snapshot_every = 10", "snapshot_every = 2"),
        ('directory = "output"', f'directory = "{tmp_path / "output"}"'),
    ]
    if example == GAUSS:
        changes.append(
            ('name = "gauss_pulse"', 'name = "gauss_pulse"\ngauss_width = 3')
        )
    else:
        changes.append(('name = "two_pulses"', 'name = "two_pulses"\ngauss_width = 2'))
    file.write_text(replace_once(file.read_text(), changes))
    return file


def replace_once(text, changes):
    """Replace each old line by the new one; each old line must be there once."""
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def copy_example(example, tmp_path):
    """Copy an example and point its case folder to the copy; return its settings."""
    folder = Path(shutil.copytree(EXAMPLES / example, tmp_path / example))
    file = folder / "settings.toml"
    if example == TWO:
        text = replace_once(
            file.read_text(), [(f'"~/crunja/usr/example/{TWO}"', f'"{folder}"')]
        )
        file.write_text(text)
    return file


# --- the settings as they are in the repository ---------------------------------------


@pytest.mark.parametrize("example", [GAUSS, TWO])
def test_settings_load(example):
    settings = load_settings(EXAMPLES / example / "settings.toml")
    assert settings.geometry.n == (100, 100, 100)
    assert settings.geometry.x_max == (1.0, 1.0, 1.0)  # dx = 1 cm
    assert settings.time.dt == 2e-5 and settings.time.steps == 50
    assert settings.filter is not None and settings.filter.name == "explicit_central_o6"
    assert settings.io.directory == "output"


@pytest.mark.parametrize("example", [GAUSS, TWO])
def test_settings_choose_blocks_and_output(example):
    settings = load_settings(EXAMPLES / example / "settings.toml")
    assert settings.diff == "explicit_central_o6"
    assert settings.time_stepper == "rk4"
    assert settings.io.snapshot_every == 10 and settings.io.fields == ("pressure",)
    name = {GAUSS: "gauss_pulse", TWO: "two_pulses"}[example]
    assert settings.initial_condition.name == name


@pytest.mark.parametrize("example", [GAUSS, TWO])
def test_example_builds_at_full_size(example, tmp_path, blocks):
    # build checks the time step against the stability limit, without running a step.
    sim = build(tomllib.loads(copy_example(example, tmp_path).read_text()))
    assert sim.initial_state["pressure"].shape == (100, 100, 100)


def test_first_example_needs_no_case_folder():
    assert load_settings(EXAMPLES / GAUSS / "settings.toml").case_folder is None
    folder = load_settings(EXAMPLES / TWO / "settings.toml").case_folder
    assert folder == f"~/crunja/usr/example/{TWO}"


# --- runs on a small grid -------------------------------------------------------------


@pytest.mark.parametrize("example", [GAUSS, TWO])
def test_example_runs_on_a_small_grid(example, tmp_path, blocks):
    folder = crunja.run(small(example, tmp_path))
    data = crunja.read(folder)
    assert data.step.tolist() == [0, 2, 4]
    assert list(data.fields) == ["pressure"]
    assert np.all(np.isfinite(data.fields["pressure"]))


def test_two_pulses_are_the_sum_of_two_pulses(tmp_path, blocks):
    settings = tomllib.loads(small(TWO, tmp_path).read_text())
    two = build(settings).initial_state["pressure"]
    expected = 0
    for center in ([0.35, 0.5, 0.5], [0.65, 0.5, 0.5]):
        one = dict(
            settings,
            initial_condition={
                "name": "gauss_pulse",
                "center": center,
                "gauss_width": 2,
            },
        )
        del one["case"]
        expected = expected + build(one).initial_state["pressure"]
    # The example takes the plain distance, the built-in pulse the periodic one;
    # they differ only far from the centres, where the pulse is below 1e-6.
    np.testing.assert_allclose(two, expected, rtol=0, atol=1e-5)
    # The centres lie between grid points of the small grid, so the peak is below 10 Pa.
    assert 9.0 < float(np.max(two)) <= 10.0


def test_two_pulses_store_their_options(tmp_path, blocks):
    folder = crunja.run(small(TWO, tmp_path))
    options = crunja.read(folder).settings["initial_condition"]
    assert options == {
        "name": "two_pulses",
        "centers": [[0.35, 0.5, 0.5], [0.65, 0.5, 0.5]],
        "amplitude": 10.0,
        "gauss_width": 2,
    }


def test_two_pulses_from_the_terminal(tmp_path, blocks, monkeypatch, capsys):
    file = small(TWO, tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", str(file)]) == 0
    assert main(["plot_slice", "output"]) == 0
    assert Path("pressure_2.png").exists()
    assert capsys.readouterr().out.endswith("saved: pressure_2.png\n")


def test_run_script_saves_the_picture(tmp_path):
    # run.py starts from its own folder and writes the output where it is started.
    file = small(GAUSS, tmp_path)
    text = file.read_text().replace(
        f'directory = "{tmp_path / "output"}"', 'directory = "output"'
    )
    file.write_text(text)
    work = tmp_path / "work"
    work.mkdir()
    env = {**os.environ, "MPLBACKEND": "Agg"}
    done = subprocess.run(
        [sys.executable, str(file.parent / "run.py")],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    assert (work / "output" / "pressure.png").exists()
    assert "step 4 of 4" in done.stdout + done.stderr


# --- the repository -------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("git") is None or not (REPOSITORY / ".git").exists(),
    reason="needs the git repository",
)
@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        (f"usr/example/{TWO}/pulse.py", False),
        ("usr/example/new_case/settings.toml", False),
        ("usr/hoelter/my_case/settings.toml", True),
        ("usr/notes.txt", True),
    ],
)
def test_git_keeps_only_the_examples(path, ignored):
    done = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path], cwd=REPOSITORY
    )
    assert done.returncode == (0 if ignored else 1)


def test_timing_script(tmp_path):
    script = REPOSITORY / "benchmarks" / "gauss_pulse_timing.py"
    done = subprocess.run(
        [sys.executable, str(script), "--n", "16", "--steps", "3"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout
    for word in ("device:", "precision: single", "grid: 16 x 16 x 16", "steps: 3"):
        assert word in out
    assert "million grid-point updates per second" in out


def test_two_pulses_in_2d(tmp_path, blocks):
    # The width counts grid spacings of the directions with more than one point, and
    # the pulses lie in the plane, whatever their coordinate along x3.
    settings = tomllib.loads(small(TWO, tmp_path).read_text())
    full = np.asarray(build(settings).initial_state["pressure"])
    settings["geometry"]["n"] = [32, 32, 1]
    flat = np.asarray(build(settings).initial_state["pressure"])
    assert flat.shape == (32, 32, 1)
    # The plane of the 3D pulses next to their centres, x3 = 0.5, is point 16.
    np.testing.assert_allclose(flat[:, :, 0], full[:, :, 16], rtol=1e-6)
