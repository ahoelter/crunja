"""The summary of a run: one line per section of the settings stored with it."""

import dataclasses
import logging
import shutil
import tomllib
from pathlib import Path

import pytest

import crunja
from crunja import registry
from crunja.simulation import build, run
from crunja.state import zeros_state

VELOCITIES = ("velocity_1", "velocity_2", "velocity_3")
EXAMPLES = Path(__file__).resolve().parents[1] / "usr" / "example"


@pytest.fixture
def case(minimal_settings):
    """A small box of 1 m with every kind of block, and a pulse that fits."""
    s = minimal_settings
    s["geometry"] = {"n": [16, 16, 16], "x_min": [0, 0, 0], "x_max": [1, 1, 1]}
    s["material"] = {"rho0": 1.2, "c0": 340.0}
    s["discretisation"] = {
        "diff": "explicit_central_o6",
        "time": "rk4",
        "precision": "single",
    }
    s["filter"] = {"name": "explicit_central_o6"}
    s["time"] = {"steps": 10, "dt": 2e-5}
    s["initial_condition"] = {"name": "gauss_pulse", "gauss_width": 1.5}
    s["io"] = {"directory": "out", "snapshot_every": 4, "fields": ["pressure"]}
    return s


def described(sim):
    """Return the lines of the summary by the name of their section."""
    lines = crunja.describe(sim).split("\n")
    sections = dict(line.split(": ", 1) for line in lines)
    assert len(sections) == len(lines)  # one line per section
    return sections


def with_stored(sim, **sections):
    """Return the run with sections added to its stored settings, or extended."""
    stored = dict(sim.settings.resolved)
    for name, table in sections.items():
        stored[name] = {**stored.get(name, {}), **table}
    return sim._replace(settings=dataclasses.replace(sim.settings, resolved=stored))


def entries(line):
    """Return the entries of a line; commas inside brackets do not separate them."""
    found, depth = [""], 0
    for char in line:
        depth += (char in "[{") - (char in "]}")
        if char == "," and depth == 0:
            found.append("")
        else:
            found[-1] += char
    return [entry.strip() for entry in found]


# --- the lines ------------------------------------------------------------------------

# The entries each line must hold; further ones may stand between them.
EXPECTED = {
    "equations": ["linear_acoustic_p_u", "fields collocated"],
    "material": ["rho0 = 1.2 kg/m^3", "p0 = 99085.7 Pa", "c0 = 340 m/s", "gamma = 1.4"],
    "geometry": ["16 x 16 x 16 points", "dx = 0.0625 m", "box 0 to 1 m"],
    "discretisation": [
        "diff = explicit_central_o6",
        "time = rk4",
        "precision = single",
    ],
    "parallelism": ["single"],
    "filter": ["explicit_central_o6", "every step", "alpha = 0.0"],
    "time": ["10 steps", "dt = 2e-05 s", "end at 0.0002 s"],
    "initial_condition": [
        "gauss_pulse",
        "amplitude = 10.0",
        "gauss_width = 1.5",
        "center = [0.5, 0.5, 0.5]",
    ],
    "io": [
        "hdf5 in out",
        "fields = [pressure]",
        "snapshot_every = 4",
        "overwrite = true",
        "progress_every = 100",
    ],
}


@pytest.mark.parametrize("section", EXPECTED)
def test_line_of_a_section(case, section):
    found = entries(described(build(case))[section])
    assert set(EXPECTED[section]) <= set(found)
    if section in ("equations", "parallelism", "filter", "initial_condition"):
        assert found[0] == EXPECTED[section][0]  # the block comes first


def test_directions_are_periodic(case):
    line = described(build(case))["geometry"]
    assert "periodic in x1, x2, x3" in line and "inactive" not in line


def test_sections_come_in_the_order_of_a_settings_file(case):
    names = [name for name in described(build(case)) if name in EXPECTED]
    assert names == list(EXPECTED)


def test_time_step_is_named_once(case):
    found = entries(described(build(case))["time"])
    assert [e for e in found if e.startswith("dt = ")] == ["dt = 2e-05 s"]


def test_time_line_with_a_cfl_number(case):
    case["time"] = {"steps": 10, "cfl": 0.5}
    sim = build(case)
    found = entries(described(sim)["time"])
    assert "cfl = 0.5" in found and f"dt = {sim.dt:.6g} s" in found
    assert f"end at {10 * sim.dt:.6g} s" in found


def test_box_with_unequal_sides_and_a_single_point(case):
    # x3 has one point: no spacing between points, and nothing is periodic along it.
    case["geometry"] = {"n": [16, 32, 1], "x_min": [0, -1, 0], "x_max": [1, 3, 1]}
    case["initial_condition"]["gauss_width"] = 0.5
    line = described(build(case))["geometry"]
    for part in (
        "16 x 32 x 1 points",
        "dx = [0.0625, 0.125] m",
        "box [0, -1, 0] to [1, 3, 1] m",
        "periodic in x1, x2, inactive in x3",
    ):
        assert part in line


def test_box_far_from_the_origin(case):
    corners = {"x_min": [1e6, 0, 0], "x_max": [1e6 + 1, 1, 1]}
    case["geometry"].update(corners)
    case["initial_condition"]["center"] = [1e6 + 0.5, 0.5, 0.5]
    line = described(build(case))["geometry"]
    assert "box [1000000, 0, 0] to [1000001, 1, 1] m" in line


@pytest.mark.parametrize(
    ("every", "text"),
    [
        (1, "every step"),
        (10, "every 10 steps"),
        ([1, 2, 0], "every = [1, 2, 0]"),
        (0, "never applied (every = 0)"),
    ],
)
def test_filter_interval(case, every, text):
    case["filter"]["every"] = every
    assert text in entries(described(build(case))["filter"])


def test_run_without_a_filter_says_so(case):
    del case["filter"]
    assert described(build(case))["filter"] == "none"


def test_all_fields_are_written_by_default(case):
    del case["io"]["fields"]
    assert "all fields" in entries(described(build(case))["io"])


@pytest.mark.parametrize(
    ("positions", "text"),
    [
        ({"velocity_1": (0.5, 0.0, 0.0)}, "fields staggered"),
        # All fields at the centre of the cell: they still share their points.
        (dict.fromkeys(("pressure", *VELOCITIES), (0.5,) * 3), "fields collocated"),
    ],
)
def test_arrangement_of_the_fields(case, positions, text):
    sim = build(case)
    fields = tuple(
        dataclasses.replace(f, position=positions.get(f.name, f.position))
        for f in sim.fields
    )
    assert text in entries(described(sim._replace(fields=fields))["equations"])


# --- nothing is left out --------------------------------------------------------------


def test_new_option_of_a_known_section_appears(case):
    sim = build(case)
    for section in sim.settings.resolved:
        line = described(with_stored(sim, **{section: {"new_key": [1, "a"]}}))[section]
        assert "new_key = [1, a]" in entries(line), section


def test_unknown_section_appears(case):
    objects = {"name": "stl", "file": "head.stl", "center": [0.5, 0.5, 0.5]}
    line = described(with_stored(build(case), objects=objects))["objects"]
    assert entries(line) == ["stl", "file = head.stl", "center = [0.5, 0.5, 0.5]"]


def test_section_that_is_a_list_of_tables_appears(case):
    sim = build(case)
    tables = ({"name": "a", "file": "x"}, {"name": "b", "file": "y"})
    stored = {**sim.settings.resolved, "objects": tables}
    settings = dataclasses.replace(sim.settings, resolved=stored)
    line = described(sim._replace(settings=settings))["objects"]
    assert line == "[{name = a, file = x}, {name = b, file = y}]"


def test_options_of_an_own_block_appear(case):
    def silence(grid, equations, params, options):
        options.get("level", 3)
        return zeros_state(grid, equations.fields)

    line = described(build(case, initial_condition=silence))["initial_condition"]
    assert line.startswith("passed directly: ") and "level = 3" in entries(line)


def test_blocks_passed_directly_appear(case):
    del case["filter"]

    def my_diff(grid, fill_edge):
        return registry.get("diff", "explicit_central_o2")(grid, fill_edge)

    def my_filter(options, grid, fill_edge):
        return lambda field, axis: field

    lines = described(build(case, diff=my_diff, filter=my_filter))
    assert "my_diff" in lines["discretisation"]
    assert "my_filter" in lines["filter"] and "every step" in lines["filter"]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("a b.wav", "a b.wav"),
        ("a, b = 3", '"a, b = 3"'),
        ("two\nlines", '"two\\nlines"'),
        ("", '""'),
        ({"x": True, "y": [1, 2.5]}, "{x = true, y = [1, 2.5]}"),
        (list(range(10)), "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]"),
        (list(range(100)), "[0, 1, 2, ... 100 values]"),
    ],
)
def test_values_are_shown_on_one_line(case, value, text):
    sim = with_stored(build(case), objects={"name": "stl", "key": value})
    assert described(sim)["objects"] == f"stl, key = {text}"


@pytest.mark.parametrize("example", ["gauss_pulse_periodic", "two_pulses_periodic"])
def test_summary_names_every_option_of_the_examples(example, tmp_path, monkeypatch):
    # A copy, as a case folder is loaded once per process; its block is gone after.
    copy = {kind: dict(named) for kind, named in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", copy)
    folder = shutil.copytree(EXAMPLES / example, tmp_path / example)
    settings = tomllib.loads((EXAMPLES / example / "settings.toml").read_text())
    if "case" in settings:
        settings["case"]["folder"] = str(folder)
    sim = build(settings)
    lines, stored = described(sim), sim.settings.resolved
    assert set(stored) <= set(lines)
    if "case" in settings:
        assert lines["case"] == str(folder)
    # Shown in other words: the points, the box, the steps and the output folder.
    reworded = {"name", "folder", "n", "x_min", "x_max", "steps", "every"}
    reworded |= {"format", "directory"}
    for section, table in stored.items():
        for key in set(table) - reworded:
            assert f"{key} = " in lines[section], (section, key)


# --- where it is shown ----------------------------------------------------------------


def test_run_logs_the_summary_before_the_first_step(case, tmp_path, caplog):
    case["io"]["directory"] = str(tmp_path / "out")
    case["time"]["steps"] = 2
    with caplog.at_level(logging.INFO, logger="crunja"):
        run(case)
    messages = [r.getMessage() for r in caplog.records]
    at = [messages.index(line) for line in crunja.describe(build(case)).split("\n")]
    compiled = next(k for k, m in enumerate(messages) if m.startswith("compiled in "))
    assert at == sorted(at) and at[-1] < compiled
