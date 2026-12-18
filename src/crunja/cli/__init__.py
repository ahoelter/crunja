"""The command ``crunja``, with one subcommand per task.

- ``crunja run settings.toml``: run a case (:mod:`crunja.cli.run`).
- ``crunja plot_slice RESULTS``: save a plane through a stored field as a picture
  (:mod:`crunja.cli.plot`).

The exit code is 0 on success, 2 if the command line or what it names is wrong, and 1
if a run stops or something the command needs is missing.
"""

import argparse
from collections.abc import Sequence

import crunja
from crunja.cli import plot, run

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crunja", description="Run crunja cases and plot their output."
    )
    parser.add_argument(
        "--version", action="version", version=f"crunja {crunja.__version__}"
    )
    commands = parser.add_subparsers(required=True, metavar="command")
    run.add_command(commands)
    plot.add_command(commands)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command ``crunja``.

    Parameters
    ----------
    arguments : sequence of str, optional
        The arguments of the command; those of the process by default.

    Returns
    -------
    int
        The exit code: 0 on success, 2 if the settings or the options are wrong, 1 if
        a run stops or matplotlib is missing. A wrong command line ends the process
        with code 2. Other errors, such as one in a block of the user, are raised.
    """
    parsed = _parser().parse_args(arguments)
    exit_code: int = parsed.command(parsed)
    return exit_code
