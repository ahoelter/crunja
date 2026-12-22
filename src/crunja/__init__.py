"""Finite-difference time-domain framework with gradient-based optimization."""

# Importing the packages of the building blocks registers the built-in blocks; plot
# imports matplotlib only when a plot is made.
from crunja import (  # noqa: F401
    diff,
    equations,
    filter,
    initial_condition,
    io,
    parallelism,
    plot,
    time,
)
from crunja.io import read
from crunja.registry import register
from crunja.settings import load_settings
from crunja.simulation import Simulation, advance, build, run
from crunja.summary import describe

__all__ = [
    "Simulation",
    "advance",
    "build",
    "describe",
    "load_settings",
    "read",
    "register",
    "run",
]

__version__ = "0.1.0.dev0"
