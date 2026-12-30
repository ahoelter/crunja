"""Draw the throughput figure of the README and print its table.

    python benchmarks/throughput_figure.py benchmarks/results/*.jsonl

Reads the result lines of ``gauss_pulse_timing.py`` and of CRUNA, which are described in
``benchmarks/results/README.md``. Writes ``throughput_light.svg`` and
``throughput_dark.svg`` into the folder ``--output`` and prints the table in Markdown.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draws into files only, works without a display

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]

# Label in the result files -> name in the figure, name in the table, color. The order
# is the one of the table. One color per processor; the names tell node and core apart.
HARDWARE = {
    "NVIDIA H200": ("H200", "NVIDIA H200", "blue"),
    "NVIDIA A100 80 GB": ("A100", "NVIDIA A100 80 GB", "orange"),
    "2 x AMD EPYC 9654, 192 cores": (
        "192 CPU cores",
        "2 × AMD EPYC 9654, all 192 cores",
        "green",
    ),
    "2 x AMD EPYC 9654, 1 core": ("1 CPU core", "AMD EPYC 9654, one core", "green"),
}
# Code -> line and marker: the codes differ in more than one way, never in the color.
CODES: dict[str, dict[str, Any]] = {
    "crunja": {"linestyle": "-", "marker": "o"},
    "CRUNA": {"linestyle": (0, (4, 2)), "marker": "s", "markerfacecolor": "none"},
}
PRECISIONS = ("single", "double")
# The colors of each version keep apart for color-blind readers, too.
THEMES = {
    "light": {
        "blue": "#257de0",
        "orange": "#f47230",
        "green": "#00b894",
        "text": "#191919",
        "grid": "#dddddd",
    },
    "dark": {
        "blue": "#338ced",
        "orange": "#e76624",
        "green": "#00a888",
        "text": "#efefef",
        "grid": "#3a3f47",
    },
}


def read_results(paths: list[Path]) -> list[dict[str, Any]]:
    """Read the result lines; stop at one that would be drawn wrongly or not at all."""
    results = []
    known = {"label": HARDWARE, "code": CODES, "precision": PRECISIONS}
    measured = set()
    for path in paths:
        for number, text in enumerate(path.read_text().splitlines(), start=1):
            line = json.loads(text)
            place = f"{path.name}, line {number}"
            commit = line["commit"]
            if commit is None or commit.endswith("-dirty"):
                raise SystemExit(f"{place}: the commit {commit} does not name the code")
            for entry, values in known.items():
                if line[entry] not in values:
                    names = ", ".join(values)
                    raise SystemExit(
                        f"{place}: {entry} {line[entry]!r} is not one of: {names}"
                    )
            case = (*(line[entry] for entry in known), *line["n"])
            if case in measured:
                raise SystemExit(f"{place}: this grid was measured twice")
            measured.add(case)
            results.append(line)
    return results


def series(
    results: list[dict[str, Any]], label: str, code: str, precision: str
) -> list[dict[str, Any]]:
    """Return the results of one line of the figure, from the smallest grid on."""
    chosen = (label, code, precision)
    lines = [r for r in results if (r["label"], r["code"], r["precision"]) == chosen]
    return sorted(lines, key=lambda line: math.prod(line["n"]))


def with_unit(million_per_second: float) -> str:
    """Return a throughput with three digits and its unit."""
    if round(million_per_second) >= 1000:
        value, unit = million_per_second / 1000, "billion/s"
    else:
        value, unit = million_per_second, "million/s"
    # "#" keeps zeros at the end, such as 25.0, but also the point of 151.
    return f"{f'{value:#.3g}'.rstrip('.')} {unit}"


def table(results: list[dict[str, Any]]) -> str:
    """Return the highest throughput and the largest grid of each device in Markdown."""
    rows = [
        "| Hardware | Code | Highest, single | Highest, double "
        "| Largest grid, single | Largest grid, double |",
        "|---|---|---|---|---|---|",
    ]
    for label, (_, name, _) in HARDWARE.items():
        for code in CODES:
            highest, largest = [], []
            for precision in PRECISIONS:
                lines = series(results, label, code, precision)
                if not lines:
                    highest.append("–")
                    largest.append("–")
                    continue
                peak = max(lines, key=lambda line: line["million_updates_per_second"])
                speed = with_unit(peak["million_updates_per_second"])
                highest.append(f"{speed} ({peak['n'][0]}³)")
                # The CPU runs did not go up to the limit of the memory.
                note = " (tested)" if lines[-1]["platform"] == "cpu" else ""
                largest.append(f"{lines[-1]['n'][0]}³{note}")
            if set(highest) != {"–"}:
                rows.append("| " + " | ".join([name, code, *highest, *largest]) + " |")
    return "\n".join(rows)


def draw(results: list[dict[str, Any]], theme: dict[str, str]) -> Figure:
    """Draw the throughput over the number of grid points, one panel per precision."""
    text = theme["text"]
    figure, panels = plt.subplots(
        1, 2, figsize=(9, 4.4), sharey=True, layout="constrained"
    )
    for panel, precision in zip(panels, PRECISIONS, strict=True):
        for label, (name, _, color) in HARDWARE.items():
            ends = []
            for code, style in CODES.items():
                lines = series(results, label, code, precision)
                if not lines:
                    continue
                points = [math.prod(line["n"]) for line in lines]
                updates = [1e6 * line["million_updates_per_second"] for line in lines]
                panel.plot(
                    points,
                    updates,
                    color=theme[color],
                    linewidth=2,
                    markersize=6,
                    **style,
                )
                ends.append((points[-1], updates[-1]))
            # One name for both codes where their lines end close to each other.
            if len(ends) == 2 and abs(math.log(ends[0][1] / ends[1][1])) < 1:
                (x, first), (_, second) = ends
                ends = [(x, math.sqrt(first * second))]
            for end in ends:
                panel.annotate(
                    name,
                    end,
                    xytext=(9, 0),
                    textcoords="offset points",
                    verticalalignment="center",
                    color=text,
                )
        panel.set_title(f"{precision.capitalize()} precision", color=text, fontsize=11)
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_xlim(1.6e5, 5e10)  # room for the names at the right
        panel.set_ylim(1e6, 1e10)
        sizes = (64, 128, 256, 512, 1024)
        panel.set_xticks([n**3 for n in sizes], [f"{n}³" for n in sizes])
        panel.set_yticks(
            [1e6, 1e7, 1e8, 1e9, 1e10],
            ["1 million", "10 million", "100 million", "1 billion", "10 billion"],
        )
        panel.minorticks_off()
        panel.set_xlabel("Grid points", color=text)
        panel.grid(color=theme["grid"], linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(colors=text, length=0)
        panel.spines[:].set_visible(False)
    panels[0].set_ylabel("Grid-point updates per second", color=text)
    handles = [
        Line2D([], [], color=text, linewidth=2, markersize=6, label=code, **style)
        for code, style in CODES.items()
    ]
    figure.legend(
        handles=handles,
        loc="outside upper center",
        ncols=len(handles),
        frameon=False,
        labelcolor=text,
        handlelength=3.5,
    )
    return figure


def main() -> None:
    """Read the options and the results, write both figures and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, nargs="+", help="files with result lines")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY / "docs" / "_static",
        help="folder for the figures",
    )
    arguments = parser.parse_args()
    results = read_results(arguments.results)
    # The same results give the same file.
    plt.rcParams["svg.hashsalt"] = "crunja"
    for name, theme in THEMES.items():
        figure = draw(results, theme)
        path = arguments.output / f"throughput_{name}.svg"
        figure.savefig(path, transparent=True, metadata={"Date": None})
        plt.close(figure)
    print(table(results))


if __name__ == "__main__":
    main()
