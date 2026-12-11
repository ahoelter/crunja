"""Finite-difference time-domain framework with gradient-based optimization."""

# Importing the packages of the building blocks registers the built-in blocks.
from crunja import (  # noqa: F401
    diff,
    equations,
    filter,
    initial_condition,
    parallelism,
    time,
)
from crunja.registry import register
from crunja.settings import load_settings
from crunja.simulation import Simulation, advance, build

__all__ = ["Simulation", "advance", "build", "load_settings", "register"]

__version__ = "0.1.0.dev0"
