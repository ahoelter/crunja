"""The command ``crunja plot_slice RESULTS``."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import crunja  # noqa: E402
import crunja.cli.plot  # noqa: E402
from crunja.cli import main  # noqa: E402
from crunja.io.hdf5 import FILE_NAME  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:the Gaussian pulse does not fit")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Results with three snapshots, moved away from the folder of the run."""
    folder = tmp_path_factory.mktemp("cli_plot")
    run_dir = crunja.run(
        {
            "equations": {"name": "linear_acoustic_p_u"},
            "geometry": {"n": [8, 6, 4], "x_min": [0, 0, 0], "x_max": [1, 0.6, 0.4]},
            "discretisation": {"diff": "explicit_central_o2", "time": "rk4"},
            "time": {"steps": 2, "cfl": 0.5},
            "initial_condition": {"name": "gauss_pulse", "gauss_width": 1.0},
            "io": {"directory": str(folder / "run"), "snapshot_every": 1},
        }
    )
    return Path(shutil.move(run_dir, folder / "moved"))


@pytest.fixture
def calls(monkeypatch):
    """Record the arguments of plot_slice and use_latex, and still call them."""
    made = []

    def plot_slice(*args, **kwargs):
        # The axes are the command's own, in a figure that pyplot does not know.
        ax = kwargs.pop("ax")
        assert ax.figure not in map(plt.figure, plt.get_fignums())
        made.append(("plot_slice", args, kwargs))
        return real_plot(*args, ax=ax, **kwargs)

    def use_latex(*args, **kwargs):
        # Changes a setting as the real one does, without needing LaTeX.
        made.append(("use_latex", args, kwargs))
        matplotlib.rcParams["font.size"] = 7.5

    real_plot = crunja.cli.plot.plot_slice
    monkeypatch.setattr(crunja.cli.plot, "plot_slice", plot_slice)
    monkeypatch.setattr(crunja.cli.plot, "use_latex", use_latex)
    return made


@pytest.fixture(autouse=True)
def work_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# --- a picture ------------------------------------------------------------------------


def test_saves_the_last_snapshot_by_default(results, calls, capsys):
    assert main(["plot_slice", str(results)]) == 0
    assert Path("pressure_2.png").read_bytes().startswith(b"\x89PNG")
    assert capsys.readouterr() == ("saved: pressure_2.png\n", "")
    (name, args, kwargs) = calls[-1]
    assert (name, args) == ("plot_slice", (str(results), "pressure"))
    assert kwargs == {
        "snapshot": 2,
        "normal": "x3",
        "at": None,
        "vmax": None,
        "cmap": "RdBu_r",
    }


def test_options_are_passed_on(results, calls):
    arguments = ["plot_slice", str(results), "--field", "velocity_1"]
    arguments += ["--snapshot", "1", "--normal", "x1", "--at", "0.3"]
    arguments += ["--vmax", "5", "--cmap", "viridis", "-o", "u1.pdf", "--dpi", "50"]
    assert main(arguments) == 0
    assert Path("u1.pdf").read_bytes().startswith(b"%PDF")
    (name, args, kwargs) = calls[-1]
    assert args == (str(results), "velocity_1")
    assert kwargs == {
        "snapshot": 1,
        "normal": "x1",
        "at": 0.3,
        "vmax": 5.0,
        "cmap": "viridis",
    }


@pytest.mark.parametrize(("given", "number"), [("-1", 2), ("-3", 0), ("0", 0)])
def test_name_holds_the_number_of_the_snapshot(results, given, number):
    assert main(["plot_slice", str(results), "--snapshot", given]) == 0
    assert Path(f"pressure_{number}.png").exists()


def test_resolution_and_margin(results, monkeypatch):
    saved = []
    savefig = plt.Figure.savefig
    monkeypatch.setattr(
        plt.Figure,
        "savefig",
        lambda self, *a, **k: saved.append(k) or savefig(self, *a, **k),
    )
    main(["plot_slice", str(results)])
    main(["plot_slice", str(results), "--dpi", "50"])
    assert [k["dpi"] for k in saved] == [200, 50]
    # Cut to what is drawn, with a narrow margin, as in a publication.
    assert all(k["bbox_inches"] == "tight" and k["pad_inches"] == 0.01 for k in saved)


@pytest.mark.parametrize("options", [[], ["--cmap", "no_such_map"], ["--at", "2"]])
def test_no_figure_is_left_open(results, options):
    before = plt.get_fignums()
    main(["plot_slice", str(results), *options])
    assert plt.get_fignums() == before


@pytest.mark.parametrize(
    ("output", "saved"),
    [("out", "out.png"), ("out.", "out.png"), ("a.b.pdf", "a.b.pdf")],
)
def test_saved_line_names_the_file_written(results, capsys, output, saved):
    assert main(["plot_slice", str(results), "-o", output]) == 0
    assert capsys.readouterr().out == f"saved: {saved}\n"
    assert [p.name for p in Path().iterdir()] == [saved]


@pytest.mark.parametrize("output", ["", "folder"])
def test_output_that_is_no_file_name(results, capsys, output):
    Path("folder").mkdir()
    assert main(["plot_slice", str(results), "-o", output]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert [p.name for p in Path().iterdir()] == ["folder"]


def test_backend_of_matplotlib_is_not_used(results, monkeypatch):
    # The command makes its figure without pyplot, so it needs no window system.
    def fail(*args, **kwargs):
        raise AssertionError("pyplot made a figure")

    monkeypatch.setattr(plt, "figure", fail)
    monkeypatch.setattr(plt, "subplots", fail)
    assert main(["plot_slice", str(results)]) == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [(["--latex"], {}), (["--latex", "--font-size", "8"], {"font_size": 8.0})],
)
def test_latex(results, calls, options, expected):
    size = matplotlib.rcParams["font.size"]
    assert main(["plot_slice", str(results), *options]) == 0
    assert calls[0] == ("use_latex", (), expected)
    # The settings of matplotlib are as before, also when main is called from Python.
    assert matplotlib.rcParams["font.size"] == size != 7.5


def test_font_size_without_latex(results, capsys):
    assert main(["plot_slice", str(results), "--font-size", "8"]) == 2
    assert "--font-size needs --latex" in capsys.readouterr().err


# --- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--field", "density"], "error: no field 'density' in "),
        (["--snapshot", "3"], "error: snapshot 3 does not exist; the run has 3 "),
        (["--snapshot", "-4"], "error: snapshot -4 does not exist; the run has 3 "),
        (["--at", "2.0"], "error: at = 2.0 lies outside the box"),
        (["--vmax", "0"], "error: vmax must be a finite number > 0"),
        (["--cmap", "no_such_map"], "error: no colour map named 'no_such_map'"),
    ],
)
def test_wrong_options_give_one_line_and_exit_code_2(results, capsys, options, message):
    assert main(["plot_slice", str(results), *options]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.startswith(message) and err.count("\n") == 1
    assert list(Path().iterdir()) == []


@pytest.mark.parametrize("folder", ["missing", "."])
def test_folder_without_results(capsys, folder):
    assert main(["plot_slice", folder]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "cannot read" not in err  # nothing is damaged, there is nothing


def test_damaged_results(capsys):
    Path("run").mkdir()
    Path("run", FILE_NAME).write_bytes(b"not HDF5")
    assert main(["plot_slice", "run"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: cannot read the results in 'run': ")
    assert err.count("\n") == 1


def test_picture_that_cannot_be_saved(results, capsys):
    assert main(["plot_slice", str(results), "-o", "no/such/folder/p.png"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: cannot save the picture 'no/such/folder/p.png': ")
    assert err.count("\n") == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["plot_slice"],
        ["plot_slice", "a", "b"],
        ["plot_slice", ".", "--normal", "x4"],
        ["plot_slice", ".", "--snapshot", "1.5"],
        ["plot_slice", ".", "--at", "middle"],
    ],
)
def test_wrong_command_line(arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2
    assert "usage: crunja" in capsys.readouterr().err


HINT = 'error: the plots of crunja need matplotlib: pip install "crunja[plot]"\n'


@pytest.mark.parametrize("options", [[], ["--latex"]])
def test_missing_matplotlib(results, monkeypatch, capsys, options):
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.figure"):
        monkeypatch.setitem(sys.modules, name, None)
    assert main(["plot_slice", str(results), *options]) == 1
    assert capsys.readouterr().err == HINT


def test_in_its_own_process_without_a_display(results, tmp_path):
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("DISPLAY", "WAYLAND_DISPLAY")
    }
    env["MPLBACKEND"] = "TkAgg"  # a window system that cannot open here
    command = [
        sys.executable,
        "-m",
        "crunja",
        "plot_slice",
        str(results),
        "-o",
        "p.png",
    ]
    done = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "p.png").exists()


def test_help_lists_both_commands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "run" in out and "plot_slice" in out
