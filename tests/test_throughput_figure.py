"""Tests of the published throughput: the result files, the figure and the README."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
RESULTS = sorted((REPOSITORY / "benchmarks" / "results").glob("*.jsonl"))
# CRUNA with the implicit derivative: named in the README, not part of the figure.
IMPLICIT = REPOSITORY / "benchmarks" / "results" / "implicit" / "cruna.jsonl"
SCRIPT = REPOSITORY / "benchmarks" / "throughput_figure.py"


def published():
    """Return the lines of all result files."""
    return [
        json.loads(line) for path in RESULTS for line in path.read_text().splitlines()
    ]


def figure(folder, *results):
    """Run the figure script on result files; it writes into the folder."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, results), "--output", str(folder)],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=600,
    )


def result_line(**changes):
    """Return a line as the timing script writes it, with some entries changed."""
    line = {
        "code": "crunja",
        "commit": "0" * 40,
        "label": "NVIDIA H200",
        "platform": "gpu",
        "precision": "single",
        "n": [64, 64, 64],
        "steps": 10,
        "seconds": [2.0, 1.0],
        "million_updates_per_second": 2.62144,
    }
    return json.dumps(line | changes) + "\n"


@pytest.mark.parametrize(
    "path", [*RESULTS, IMPLICIT], ids=lambda path: f"{path.parent.name}/{path.name}"
)
def test_published_results_are_consistent(path):
    for line in map(json.loads, path.read_text().splitlines()):
        n1, n2, n3 = line["n"]
        updates = n1 * n2 * n3 * line["steps"] / min(line["seconds"]) / 1e6
        assert line["million_updates_per_second"] == pytest.approx(updates)
        assert len(line["seconds"]) == 3


def test_figure_script_writes_both_versions(tmp_path):
    done = figure(tmp_path, *RESULTS)
    assert done.returncode == 0, done.stderr
    light = (tmp_path / "throughput_light.svg").read_text()
    dark = (tmp_path / "throughput_dark.svg").read_text()
    assert "<svg" in light
    assert "<svg" in dark
    assert light != dark


def test_figure_shows_the_published_results():
    spec = importlib.util.spec_from_file_location("throughput_figure", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    theme = script.THEMES["light"]
    drawn = script.draw(published(), theme)
    colors = {"NVIDIA H200": "blue", "NVIDIA A100 80 GB": "orange"}  # the CPU: green
    for panel, precision in zip(drawn.axes, ("single", "double"), strict=True):
        assert precision in panel.get_title().lower()
        expected = {}
        for line in published():
            if line["precision"] == precision:
                color = theme[colors.get(line["label"], "green")]
                key = (line["label"], color, line["code"] == "CRUNA")
                point = (line["n"][0] ** 3, 1e6 * line["million_updates_per_second"])
                expected.setdefault(key, []).append(point)
        found = [
            (
                (line.get_color(), line.is_dashed()),
                [*zip(*line.get_data(), strict=True)],
            )
            for line in panel.lines
        ]
        assert len(found) == len(expected) == 6
        for (_, color, dashed), points in expected.items():
            assert ((color, dashed), sorted(points)) in found
        # Every point lies inside the panel.
        (left, right), (bottom, top) = panel.get_xlim(), panel.get_ylim()
        for _, points in found:
            assert all(left < x < right and bottom < y < top for x, y in points)


def test_readme_shows_the_table_of_the_script(tmp_path):
    done = figure(tmp_path, *RESULTS)
    assert done.returncode == 0, done.stderr
    assert "NVIDIA H200" in done.stdout
    assert done.stdout in (REPOSITORY / "README.md").read_text(encoding="utf-8")


def test_readme_text_agrees_with_the_results():
    # The numbers in the text are typed by hand; new measurements must change them.
    text = " ".join((REPOSITORY / "README.md").read_text(encoding="utf-8").split())
    lines = published()
    speed = {
        (
            line["label"].split(", ")[-1],
            line["code"],
            line["precision"],
            line["n"][0],
        ): line["million_updates_per_second"]
        for line in lines
    }
    precisions = ("single", "double")

    def ratios(of, to, *sizes):
        return [speed[*of, p, n] / speed[*to, p, n] for p in precisions for n in sizes]

    node, core = ("192 cores", "crunja"), ("1 core", "crunja")
    cruna_node, cruna_core = ("192 cores", "CRUNA"), ("1 core", "CRUNA")

    cores = ratios(node, core, 96, 192, 384, 576)
    assert f"it is {min(cores):.0f} to {max(cores):.0f} times as fast" in text
    spread = [
        100 * (max(line["seconds"]) / min(line["seconds"]) - 1)
        for line in lines
        if line["code"] == "crunja" and line["label"].endswith("192 cores")
    ]
    assert f"differ by {min(spread):.0f} to {max(spread):.0f} %" in text

    for small in ratios(cruna_node, node, 96):
        assert f"{small:.0f} times at 96³" in text
    for middle in ratios(cruna_node, node, 384):
        assert f"{middle:.1f} times at 384³" in text
    assert "At 576³ and 768³ they differ by less than a factor of 1.3" in text
    assert all(1 / 1.3 < close < 1.3 for close in ratios(node, cruna_node, 576, 768))
    single, double = ratios(node, cruna_node, 1152)
    assert (
        f"at 1152³ crunja is {single:.1f} times (single precision) and "
        f"{double:.1f} times (double precision) as fast"
    ) in text
    one = ratios(core, cruna_core, 96, 192, 384, 576)
    assert f"On one core crunja is {min(one):.0f} to {max(one):.0f} times" in text

    longer = {"192 cores": [], "1 core": []}
    for line in map(json.loads, IMPLICIT.read_text().splitlines()):
        assert line["derivative"] == "implicit"
        cores = line["label"].split(", ")[-1]
        explicit = speed[cores, "CRUNA", line["precision"], line["n"][0]]
        ratio = explicit / line["million_updates_per_second"]
        longer[cores].append(100 * (ratio - 1))
    many, single_core = longer["192 cores"], longer["1 core"]
    assert (
        f"takes {min(many):.0f} to {max(many):.0f} % longer on 192 cores and "
        f"{min(single_core):.0f} to {max(single_core):.0f} % longer on one core"
    ) in text

    (commit,) = {line["commit"] for line in lines if line["code"] == "crunja"}
    (jax_version,) = {line["jax"] for line in lines if line["code"] == "crunja"}
    (date,) = {line["date"] for line in lines}
    assert f"Measured on {date} with crunja at commit `{commit[:7]}`" in text
    assert f"JAX {jax_version}." in text


def test_readme_compares_gpus_and_cpu_on_the_same_grids():
    text = " ".join((REPOSITORY / "README.md").read_text(encoding="utf-8").split())
    speed = {
        (line["label"], line["precision"], line["n"][0]): line[
            "million_updates_per_second"
        ]
        for line in published()
        if line["code"] == "crunja"
    }
    node = {key[1:]: v for key, v in speed.items() if key[0].endswith("192 cores")}
    gpu = {key: v for key, v in speed.items() if key[0].startswith("NVIDIA")}
    faster = [v / node[key[1:]] for key, v in gpu.items() if key[1:] in node]
    assert len({key[0] for key in gpu}) == 2
    assert (
        f"on the same grid, one GPU is {min(faster):.0f} to {max(faster):.0f} times as "
        "fast as all 192 CPU cores"
    ) in text


def table_cells(done, name):
    """Return the cells of the row that begins with the name."""
    assert done.returncode == 0, done.stderr
    (row,) = [row for row in done.stdout.splitlines() if row.startswith(f"| {name} |")]
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_table_shows_the_peak_and_the_largest_grid(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(
        result_line(n=[1024] * 3, million_updates_per_second=3533.8)
        + result_line(million_updates_per_second=4705.9)
        + result_line(precision="double", million_updates_per_second=99.96)
    )
    cells = table_cells(figure(tmp_path, results), "NVIDIA H200")
    assert cells[1:] == [
        "crunja",
        "4.71 billion/s (64³)",
        "100 million/s (64³)",
        "1024³",
        "64³",
    ]


def test_table_keeps_the_columns_without_one_precision(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(result_line(precision="double", million_updates_per_second=25))
    cells = table_cells(figure(tmp_path, results), "NVIDIA H200")
    assert cells[1:] == ["crunja", "–", "25.0 million/s (64³)", "–", "64³"]


@pytest.mark.parametrize("commit", [None, "0" * 40 + "-dirty"])
def test_figure_script_refuses_results_of_unknown_code(tmp_path, commit):
    results = tmp_path / "results.jsonl"
    results.write_text(result_line() + result_line(commit=commit))
    done = figure(tmp_path, results)
    assert done.returncode != 0
    assert "results.jsonl, line 2" in done.stderr
    assert "commit" in done.stderr
    assert not (tmp_path / "throughput_light.svg").exists()


@pytest.mark.parametrize(
    ("entry", "value"),
    [("label", "my laptop"), ("code", "cruna"), ("precision", "half")],
)
def test_figure_script_refuses_what_it_would_not_draw(tmp_path, entry, value):
    results = tmp_path / "results.jsonl"
    results.write_text(result_line() + result_line(**{entry: value}))
    done = figure(tmp_path, results)
    assert done.returncode != 0
    assert "results.jsonl, line 2" in done.stderr
    assert value in done.stderr
    assert "Traceback" not in done.stderr


def test_figure_script_refuses_a_grid_measured_twice(tmp_path):
    # The timing script appends, so a second run leaves both results in the file.
    results = tmp_path / "results.jsonl"
    results.write_text(result_line() + result_line(steps=20))
    done = figure(tmp_path, results)
    assert done.returncode != 0
    assert "results.jsonl, line 2" in done.stderr
    assert "twice" in done.stderr
