"""The command ``crunja``: start a run from the terminal.

``crunja run settings.toml`` does the same as ``crunja.run("settings.toml")`` and
shows the banner, the device, the CFL number, the progress and the output folder. As
for CRUNA, whose only argument is the parameter file, the settings file alone describes
the run: the command has no options that change it. Without a file name it takes
``settings.toml`` in the current folder. JAX chooses the device; the environment
variables ``JAX_PLATFORMS`` and ``CUDA_VISIBLE_DEVICES`` limit the choice.

The exit code is 0 after a complete run, 2 if the command line or the settings are
wrong, and 1 if the run stops, for example at values that are not finite.
"""

import argparse
import contextlib
import io
import logging
import sys
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import jax

import crunja
from crunja.cli.banner import banner
from crunja.settings import SettingsError, load_settings
from crunja.simulation import NotFiniteError, OutputExistsError, run

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crunja", description="Run crunja cases.")
    parser.add_argument(
        "--version", action="version", version=f"crunja {crunja.__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    run_parser = commands.add_parser(
        "run",
        help="run a case from its settings file",
        description="Run a case from its settings file and write its output folder.",
    )
    run_parser.add_argument(
        "settings",
        nargs="?",
        default="settings.toml",
        help="settings file in TOML; by default %(default)s in the current folder",
    )
    return parser


def _show_warning(message: Warning | str, *args: Any, **kwargs: Any) -> None:
    """Print a warning as one line, without the place in the code."""
    print(f"warning: {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _messages_shown() -> Iterator[None]:
    """Show the log messages of crunja and all warnings as plain lines.

    Characters that the output cannot show, such as those of a folder name, are written
    as escapes. At the end everything is as before.
    """
    logger = logging.getLogger("crunja")
    level, propagate = logger.level, logger.propagate
    stdout = sys.stdout
    errors = stdout.errors
    handler = logging.StreamHandler(stdout)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # no second line if the program configured logging
    if isinstance(stdout, io.TextIOWrapper):
        stdout.reconfigure(errors="backslashreplace")
    try:
        with warnings.catch_warnings():  # puts showwarning back at the end
            warnings.showwarning = _show_warning
            yield
    finally:
        if isinstance(stdout, io.TextIOWrapper):
            stdout.reconfigure(errors=errors)
        logger.propagate = propagate
        logger.setLevel(level)
        logger.removeHandler(handler)


def _error(message: object) -> None:
    print(f"error: {message}", file=sys.stderr, flush=True)


def _run(file: str) -> int:
    """Run the case of a settings file; return the exit code."""
    try:
        settings = load_settings(file)
    except SettingsError as err:
        _error(err)
        return 2
    except OSError as err:
        _error(f"cannot read the settings file {file!r}: {err.strerror}")
        return 2

    print(banner(sys.stdout.encoding))
    device = jax.local_devices()[0]  # the one JAX puts the arrays on
    number = "" if device.platform == "cpu" else f" {device.id}"
    print(f"device: {device.platform}{number}", flush=True)
    try:
        with _messages_shown():
            folder = run(settings)
            print(f"output: {folder}", flush=True)
    except SettingsError as err:
        _error(err)
        return 2
    except (NotFiniteError, OutputExistsError) as err:
        _error(err)
        return 1
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command ``crunja``.

    Parameters
    ----------
    arguments : sequence of str, optional
        The arguments of the command; those of the process by default.

    Returns
    -------
    int
        The exit code: 0 after a complete run, 2 if the settings are wrong, 1 if the
        run stops. A wrong command line ends the process with code 2. Other errors,
        such as one in a block of the user, are raised.
    """
    return _run(_parser().parse_args(arguments).settings)
