"""The command ``crunja plot_slice``: save a plane through a stored field.

``crunja plot_slice RESULTS`` does the same as ``crunja.plot.plot_slice("RESULTS")`` and
saves the picture, by default as ``<field>_<snapshot>.png`` in the current folder.
``RESULTS`` is any folder that holds the output of a run, also one moved away from the
run folder. The picture is saved and never shown, so the command also works on a
cluster without a display. It is cut to what is drawn, with a margin of 0.01 inch.
"""

import argparse
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from crunja.cli.base import error
from crunja.io import read
from crunja.plot import plot_slice, use_latex
from crunja.plot.base import _pyplot

__all__ = ["add_command"]


def add_command(commands: "argparse._SubParsersAction[Any]") -> None:
    """Add the command ``plot_slice`` to the commands of ``crunja``."""
    parser = commands.add_parser(
        "plot_slice",
        help="save a plane through a stored field as a picture",
        description="Save a plane through a stored field as a picture.",
    )
    parser.add_argument("results", help="folder holding the output of a run")
    parser.add_argument("--field", default="pressure", help="default: %(default)s")
    parser.add_argument(
        "--snapshot",
        type=int,
        default=-1,
        help="number from 0; negative from the last; default: the last",
    )
    parser.add_argument(
        "--normal",
        choices=["x1", "x2", "x3"],
        default="x3",
        help="direction across the plane; default: %(default)s",
    )
    parser.add_argument(
        "--at", type=float, help="position of the plane in m; default: the middle"
    )
    parser.add_argument(
        "--vmax", type=float, help="colours from -vmax to vmax; default: largest value"
    )
    parser.add_argument(
        "--cmap", default="RdBu_r", help="colour map; default: %(default)s"
    )
    parser.add_argument("--latex", action="store_true", help="draw the text with LaTeX")
    parser.add_argument(
        "--font-size", type=float, help="font size in points; needs --latex"
    )
    parser.add_argument(
        "-o",
        "--output",
        help="file of the picture, its type from the ending (.png if it has none); "
        "default: <field>_<snapshot>.png in the current folder",
    )
    parser.add_argument(
        "--dpi", type=float, default=200, help="dots per inch; default: %(default)s"
    )
    parser.set_defaults(command=_plot_slice)


def _plot_slice(arguments: argparse.Namespace) -> int:
    """Save the picture; return the exit code."""
    if arguments.font_size is not None and not arguments.latex:
        error("--font-size needs --latex")
        return 2
    output = _output(arguments.output)
    if output is None:
        return 2
    try:
        _pyplot()  # says how to install matplotlib if it is missing
    except ImportError as err:
        error(err)
        return 1
    import matplotlib
    from matplotlib.figure import Figure

    if arguments.cmap not in matplotlib.colormaps:
        error(f"no colour map named {arguments.cmap!r}")
        return 2
    snapshot = arguments.snapshot
    try:
        # The number of the snapshot, from 0, for the name of the picture; one that
        # does not exist is passed on as given, for the error of plot_slice.
        try:
            n = len(read(arguments.results, fields=[]).time)
        except OSError as err:
            if isinstance(err, FileNotFoundError):
                raise
            error(f"cannot read the results in {arguments.results!r}: {err}")
            return 2
        if -n <= snapshot < 0:
            snapshot += n
        name = output or f"{arguments.field}_{snapshot}.png"
        with _latex(arguments, matplotlib):
            # A figure of its own, not one of pyplot: no window system is needed,
            # and nothing is left behind when the command is called from Python.
            figure = Figure(layout="constrained")
            plot_slice(
                arguments.results,
                arguments.field,
                snapshot=snapshot,
                normal=arguments.normal,
                at=arguments.at,
                vmax=arguments.vmax,
                cmap=arguments.cmap,
                ax=figure.subplots(),
            )
            try:
                # Cut to what is drawn, with a narrow margin.
                figure.savefig(
                    name, dpi=arguments.dpi, bbox_inches="tight", pad_inches=0.01
                )
            except OSError as err:
                error(f"cannot save the picture {name!r}: {err.strerror or err}")
                return 2
    except KeyError as err:
        error(err.args[0])
        return 2
    except (FileNotFoundError, IndexError, ValueError) as err:
        error(err)
        return 2
    print(f"saved: {name}", flush=True)
    return 0


def _output(output: str | None) -> str | None | Literal[""]:
    """Return the file of the picture with its ending, ``""`` for the default.

    matplotlib adds ``.png`` to a name without an ending; it is added here, so that the
    command names the file it writes. None if the name is not that of a file.
    """
    if output is None:
        return ""
    if not output or Path(output).is_dir():
        error(f"-o must name a file, not {output!r}")
        return None
    # A dot alone is no ending; Python 3.14 counts it as a suffix, earlier ones do not.
    if Path(output).suffix in ("", "."):
        output = output.rstrip(".") + ".png"
    return output


@contextlib.contextmanager
def _latex(arguments: argparse.Namespace, matplotlib: Any) -> Iterator[None]:
    """Draw with LaTeX inside the block, if asked; the settings are restored after."""
    if not arguments.latex:
        yield
        return
    with matplotlib.rc_context():
        if arguments.font_size is None:
            use_latex()
        else:
            use_latex(font_size=arguments.font_size)
        yield
