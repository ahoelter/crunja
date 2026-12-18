"""Slice plot of a stored field."""

import shutil
import subprocess
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import crunja  # noqa: E402
from crunja.io.hdf5 import FILE_NAME, HDF5  # noqa: E402
from crunja.plot import plot_slice, use_latex  # noqa: E402
from crunja.state import FieldSpec  # noqa: E402

# The pulse of the small test runs is wider than the box allows.
pytestmark = pytest.mark.filterwarnings("ignore:the Gaussian pulse does not fit")


def settings(folder, n=(8, 6, 4), x_max=(1.0, 0.6, 0.4)):
    """A short run with unequal axes, its pulse off the middle; three snapshots."""
    return {
        "equations": {"name": "linear_acoustic_p_u"},
        "geometry": {"n": list(n), "x_min": [0.0, 0.0, 0.0], "x_max": list(x_max)},
        "discretisation": {"diff": "explicit_central_o2", "time": "rk4"},
        "time": {"steps": 2, "cfl": 0.5},
        "initial_condition": {
            "name": "gauss_pulse",
            "gauss_width": 1.0,
            "center": [0.3, 0.2, 0.1],
        },
        "io": {"directory": str(folder), "snapshot_every": 1},
    }


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return crunja.run(settings(tmp_path_factory.mktemp("plot") / "run"))


@pytest.fixture(scope="module")
def data(run_dir):
    return crunja.read(run_dir)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def mesh_of(ax):
    (mesh,) = ax.collections
    return mesh


# --- the plane ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("normal", "at", "index"),
    [
        ("x3", 0.1, 1),
        ("x2", 0.32, 3),
        ("x1", 0.62, 5),
        # The box is periodic: x_max is the plane x_min, the first grid plane.
        ("x3", 0.4, 0),
        ("x3", 0.38, 0),
        ("x3", 0.34, 3),
        ("x1", 0.95, 0),
    ],
)
def test_plane_nearest_to_the_position(run_dir, data, normal, at, index):
    axis = ["x1", "x2", "x3"].index(normal)
    ax = plot_slice(run_dir, normal=normal, at=at)
    plane = np.take(data.fields["pressure"][-1], index, axis=axis)
    np.testing.assert_array_equal(
        mesh_of(ax).get_array().reshape(plane.T.shape), plane.T
    )
    across, up = (a for a in ("x1", "x2", "x3") if a != normal)
    assert ax.get_xlabel() == rf"${across[0]}_{across[1]}\mathrm{{~in~m}}$"
    assert ax.get_ylabel() == rf"${up[0]}_{up[1]}\mathrm{{~in~m}}$"
    position = getattr(data, normal)[index]
    assert ax.get_title().endswith(
        rf"{normal[0]}_{normal[1]} = {position:.4g}\mathrm{{~m}}$"
    )


@pytest.mark.parametrize(
    ("normal", "across", "up"),
    [("x3", "x1", "x2"), ("x2", "x1", "x3"), ("x1", "x2", "x3")],
)
def test_mesh_lies_on_the_grid_points(run_dir, data, normal, across, up):
    ax = plot_slice(run_dir, normal=normal)
    corners = mesh_of(ax).get_coordinates()
    centres_across = (corners[0, :-1, 0] + corners[0, 1:, 0]) / 2
    centres_up = (corners[:-1, 0, 1] + corners[1:, 0, 1]) / 2
    np.testing.assert_allclose(centres_across, getattr(data, across))
    np.testing.assert_allclose(centres_up, getattr(data, up))
    assert ax.get_aspect() == 1.0


def test_default_plane_is_the_middle_of_the_box(run_dir, data):
    # x3 from 0 to 0.4 with 4 points 0.1 apart: the middle 0.2 is the point 2.
    ax = plot_slice(run_dir)
    plane = data.fields["pressure"][-1][:, :, 2]
    np.testing.assert_array_equal(
        mesh_of(ax).get_array().reshape(plane.T.shape), plane.T
    )


def test_two_dimensional_run(tmp_path):
    run_dir = crunja.run(settings(tmp_path, n=(8, 6, 1)))
    ax = plot_slice(run_dir)
    plane = crunja.read(run_dir).fields["pressure"][-1][:, :, 0]
    np.testing.assert_array_equal(
        mesh_of(ax).get_array().reshape(plane.T.shape), plane.T
    )
    with pytest.raises(ValueError, match="x3 has one grid point.*normal = 'x3'"):
        plot_slice(run_dir, normal="x1")
    assert "x_3 = 0" in plot_slice(run_dir, at=0.0).get_title()


# --- colours --------------------------------------------------------------------------


def test_limits_are_symmetric(run_dir, data):
    mesh = mesh_of(plot_slice(run_dir))
    largest = np.abs(data.fields["pressure"][-1][:, :, 2]).max()
    assert mesh.norm.vmin == -largest and mesh.norm.vmax == largest
    assert mesh.get_cmap().name == "RdBu_r"


def test_fixed_limits_and_colour_map(run_dir):
    mesh = mesh_of(plot_slice(run_dir, vmax=5.0, cmap="viridis"))
    assert (mesh.norm.vmin, mesh.norm.vmax) == (-5.0, 5.0)
    assert mesh.get_cmap().name == "viridis"


def test_field_that_is_zero(run_dir):
    # The velocity of the initial state is zero everywhere.
    mesh = mesh_of(plot_slice(run_dir, "velocity_1", snapshot=0))
    assert (mesh.norm.vmin, mesh.norm.vmax) == (-1.0, 1.0)


def test_limits_from_the_finite_values(tmp_path):
    values = np.zeros((4, 3, 2))
    values[0, 0, :] = np.nan
    values[1, 1, :] = -2.0
    values[2, 2, :] = np.inf
    run_dir = write_fields(tmp_path / "some", [FieldSpec("p", (0, 0, 0), "Pa")], values)
    mesh = mesh_of(plot_slice(run_dir, "p"))
    assert (mesh.norm.vmin, mesh.norm.vmax) == (-2.0, 2.0)
    run_dir = write_fields(
        tmp_path / "none", [FieldSpec("p", (0, 0, 0), "Pa")], np.full((4, 3, 2), np.nan)
    )
    with pytest.raises(ValueError, match="no finite value"):
        plot_slice(run_dir, "p")


# --- labels ---------------------------------------------------------------------------


def test_colour_bar_names_symbol_and_unit(run_dir):
    ax = plot_slice(run_dir, "velocity_2")
    (bar,) = [a for a in ax.figure.axes if a is not ax]
    assert bar.get_ylabel() == r"$u_2\mathrm{~in~m/s}$"


def test_field_without_symbol_is_named(tmp_path):
    from crunja.equations import linear_acoustic_p_u

    fields = (
        FieldSpec("pressure", (0.0, 0.0, 0.0), "Pa"),
        FieldSpec("velocity_1", (0.0, 0.0, 0.0), "m/s"),
        *linear_acoustic_p_u.FIELDS[2:],
    )
    equations = linear_acoustic_p_u.LINEAR_ACOUSTIC_P_U._replace(fields=fields)
    run_dir = crunja.run(settings(tmp_path), equations=equations)
    for field, label in [
        ("pressure", r"$\mathrm{pressure}\mathrm{~in~Pa}$"),
        # The underscore is not a subscript; LaTeX would refuse a bare one.
        ("velocity_1", r"$\mathrm{velocity\_1}\mathrm{~in~m/s}$"),
        ("velocity_2", r"$u_2\mathrm{~in~m/s}$"),
    ]:
        ax = plot_slice(run_dir, field)
        (bar,) = [a for a in ax.figure.axes if a is not ax]
        assert bar.get_ylabel() == label
        ax.figure.canvas.draw()


@pytest.mark.parametrize(("snapshot", "number"), [(-1, 2), (0, 0), (1, 1), (-3, 0)])
def test_title_names_time_and_snapshot(run_dir, data, snapshot, number):
    ax = plot_slice(run_dir, snapshot=snapshot)
    time = data.time[number] * 1e3
    # All in mathematical text, so that LaTeX draws it in one font.
    assert ax.get_title().startswith(
        rf"$t = {time:.4g}\mathrm{{~ms,~snapshot~}}{number}\mathrm{{,~}}"
    )


def write_fields(run_dir, specs, values):
    """Write one snapshot of fields with the given descriptions, all with ``values``."""
    s = settings(run_dir, n=values.shape)
    s["io"]["fields"] = None
    loaded = crunja.load_settings(s)
    grid = crunja.geometry.make_grid(loaded.geometry, np.float32)
    HDF5.create(run_dir, loaded, grid, specs, {"dt": 1e-5})
    state = {spec.name: values.astype(np.float32) for spec in specs}
    HDF5.append(run_dir, state, 0.0, 0)
    return run_dir


# Names and units with characters that have a meaning in LaTeX.
AWKWARD = [
    (FieldSpec("p fluct", (0, 0, 0), "Pa"), r"$\mathrm{p\ fluct}\mathrm{~in~Pa}$"),
    (FieldSpec("mass%", (0, 0, 0), "%"), r"$\mathrm{mass\%}\mathrm{~in~\%}$"),
    (FieldSpec("rho#1", (0, 0, 0), "kg/m^3"), r"$\mathrm{rho\#1}\mathrm{~in~kg/m^3}$"),
    (
        FieldSpec("a{b}$", (0, 0, 0), "W m^-2"),
        r"$\mathrm{a\{b\}\$}\mathrm{~in~W\ m^-2}$",
    ),
    (FieldSpec("n", (0, 0, 0), ""), r"$\mathrm{n}$"),
    # Braces of a unit are math: a superscript of two characters.
    (FieldSpec("k", (0, 0, 0), "m^{-1}"), r"$\mathrm{k}\mathrm{~in~m^{-1}}$"),
]


@pytest.mark.parametrize(
    "latex",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(shutil.which("latex") is None, reason="no LaTeX"),
        ),
    ],
)
def test_awkward_names_and_units_are_drawn(tmp_path, latex):
    specs = [spec for spec, _ in AWKWARD]
    run_dir = write_fields(tmp_path, specs, np.ones((4, 3, 2)))
    with matplotlib.rc_context({"text.usetex": latex}):
        for spec, label in AWKWARD:
            ax = plot_slice(run_dir, spec.name)
            (bar,) = [a for a in ax.figure.axes if a is not ax]
            assert bar.get_ylabel() == label
            ax.figure.canvas.draw()


def test_labels_are_drawn(run_dir):
    # Mathematical text that matplotlib cannot parse fails only when it is drawn.
    ax = plot_slice(run_dir, "velocity_1")
    ax.figure.canvas.draw()


# --- what it leaves to the caller -----------------------------------------------------


def test_given_axes_are_used(run_dir, monkeypatch):
    shown, saved = [], []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    monkeypatch.setattr(plt.Figure, "savefig", lambda *a, **k: saved.append(1))
    fig, (left, right) = plt.subplots(ncols=2)
    assert plot_slice(run_dir, ax=right) is right
    assert len(left.collections) == 0 and len(right.collections) == 1
    assert shown == [] and saved == []


def test_new_figure_without_axes(run_dir):
    before = plt.get_fignums()
    ax = plot_slice(run_dir)
    assert ax.figure.number not in before
    # Title, labels and colour bar do not overlap.
    engine = ax.figure.get_layout_engine()
    assert isinstance(engine, matplotlib.layout_engine.ConstrainedLayoutEngine)


# --- errors ---------------------------------------------------------------------------


def test_unknown_field(run_dir):
    with pytest.raises(KeyError, match="density"):
        plot_slice(run_dir, "density")


@pytest.mark.parametrize("normal", ["x", "z", "x4", 3])
def test_unknown_normal(run_dir, normal):
    with pytest.raises(ValueError, match=rf"normal.*{normal}"):
        plot_slice(run_dir, normal=normal)


@pytest.mark.parametrize("snapshot", [3, -4])
def test_snapshot_that_does_not_exist(run_dir, snapshot):
    with pytest.raises(IndexError, match=rf"snapshot {snapshot}.*3 snapshots"):
        plot_slice(run_dir, snapshot=snapshot)


@pytest.mark.parametrize("snapshot", [1.0, True, [0, 1], slice(None)])
def test_snapshot_must_be_one_number(run_dir, snapshot):
    with pytest.raises(TypeError, match="snapshot"):
        plot_slice(run_dir, snapshot=snapshot)


@pytest.mark.parametrize(("normal", "at"), [("x3", 0.41), ("x3", -0.01), ("x1", 1.5)])
def test_position_outside_the_box(run_dir, normal, at):
    with pytest.raises(ValueError, match=rf"at = {at}.*{normal}.*0 .*m"):
        plot_slice(run_dir, normal=normal, at=at)


@pytest.mark.parametrize("vmax", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_limit(run_dir, vmax):
    with pytest.raises(ValueError, match="vmax"):
        plot_slice(run_dir, vmax=vmax)


def test_run_without_snapshots_yet(tmp_path):
    crunja.run(settings(tmp_path / "run"))
    with __import__("h5py").File(tmp_path / "run" / FILE_NAME, "r+") as f:
        for name in ("time", "step", *(f"fields/{n}" for n in f["fields"])):
            f[name].resize(0, axis=0)
    with pytest.raises(IndexError, match="no snapshot yet"):
        plot_slice(tmp_path / "run")


def test_snapshot_being_written(run_dir, tmp_path):
    # An append that has grown the fields but not yet written the time: the newest
    # complete snapshot is shown.
    import shutil

    import h5py

    copy = tmp_path / "copy"
    shutil.copytree(run_dir, copy)
    with h5py.File(copy / FILE_NAME, "r+") as f:
        for name in ("time", "step", *(f"fields/{n}" for n in f["fields"])):
            f[name].resize(4, axis=0)
    ax = plot_slice(copy)
    assert r"\mathrm{~ms,~snapshot~}2\mathrm{,~}" in ax.get_title()


# --- matplotlib and LaTeX -------------------------------------------------------------


def test_missing_matplotlib(run_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r'pip install "crunja\[plot\]"'):
        plot_slice(run_dir)
    with pytest.raises(ImportError, match=r'pip install "crunja\[plot\]"'):
        use_latex()


def test_importing_crunja_gives_the_plot_module_without_matplotlib():
    code = (
        "import sys, crunja; crunja.plot.plot_slice; print('matplotlib' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


def test_use_latex_changes_only_its_settings():
    with matplotlib.rc_context():
        before = dict(plt.rcParams)
        use_latex(font_size=8)
        after = dict(plt.rcParams)
        changed = {key for key in after if after[key] != before[key]}
        assert changed <= {"text.usetex", "text.latex.preamble", "font.size"}
        assert after["text.usetex"] is True
        assert r"\usepackage{amsmath}" in after["text.latex.preamble"]
        assert after["font.size"] == 8
    with matplotlib.rc_context():
        size = plt.rcParams["font.size"]
        use_latex()
        assert plt.rcParams["font.size"] == size
