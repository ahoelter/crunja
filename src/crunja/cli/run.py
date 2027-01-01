"""The command ``crunja run``: start a run from the terminal.

``crunja run settings.toml`` does the same as ``crunja.run("settings.toml")`` and shows
the banner, the date and host, the settings file, the device, the CFL number, the
summary of the run (see :func:`crunja.describe`), the time to compile, the time per call
of the time stepper, the progress with the wall time per step and the time left, and the
output folder. As for CRUNA, whose only argument is the parameter file, the settings
file alone describes the run: the command has no options that change it. Without a file
name it takes ``settings.toml`` in the current folder. JAX chooses the device; the
environment variables ``JAX_PLATFORMS`` and ``CUDA_VISIBLE_DEVICES`` limit the choice.

The exit code is 0 after a complete run, 2 if the command line or the settings are
wrong, and 1 if the run stops, for example at values that are not finite.
"""

import argparse
import contextlib
import io
import logging
import os
import platform
import sys
import warnings
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import jax

from crunja.cli.banner import banner
from crunja.cli.base import error
from crunja.settings import SettingsError, load_settings
from crunja.simulation import (
    NotFiniteError,
    OutputExistsError,
    OutputReplacedError,
    OutputWriteError,
    run,
)

__all__ = ["add_command"]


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


def _run(file: str) -> int:
    """Run the case of a settings file; return the exit code."""
    try:
        settings = load_settings(file)
    except SettingsError as err:
        error(err)
        return 2
    except OSError as err:
        error(f"cannot read the settings file {file!r}: {err.strerror}")
        return 2

    print(banner(sys.stdout.encoding))
    device = jax.local_devices()[0]  # the one JAX puts the arrays on
    number = "" if device.platform == "cpu" else f" {device.id}"
    try:
        with _messages_shown():
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"date: {now}, host: {platform.node()}")
            print(f"settings: {os.path.abspath(file)}")
            print(f"device: {device.platform}{number}", flush=True)
            folder = run(settings)
            print(f"output: {folder}", flush=True)
    except SettingsError as err:
        error(err)
        return 2
    except (
        NotFiniteError,
        OutputExistsError,
        OutputReplacedError,
        OutputWriteError,
    ) as err:
        error(err)
        return 1
    return 0


def add_command(commands: "argparse._SubParsersAction[Any]") -> None:
    """Add the command ``run`` to the commands of ``crunja``."""
    parser = commands.add_parser(
        "run",
        help="run a case from its settings file",
        description="Run a case from its settings file and write its output folder.",
    )
    parser.add_argument(
        "settings",
        nargs="?",
        default="settings.toml",
        help="settings file in TOML; by default %(default)s in the current folder",
    )
    parser.set_defaults(command=lambda arguments: _run(arguments.settings))
