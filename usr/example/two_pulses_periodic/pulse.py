"""Initial condition of this case: two Gaussian pressure pulses.

crunja runs every Python file of the case folder that the settings name, so the block
is registered before the run looks it up by its name, ``two_pulses``.
"""

import jax.numpy as jnp

import crunja
from crunja.geometry import coordinates
from crunja.state import zeros_state


@crunja.register("initial_condition", "two_pulses")
def two_pulses(grid, equations, params, options):
    """Return two Gaussian pressure pulses; all other fields are zero.

    p = amplitude · Σ exp(-r² / sigma²), with r the distance to each centre and
    sigma = gauss_width · dx. The options are read with defaults, so a run stores
    every value it used.
    """
    centers = options.get("centers", [[0.35, 0.5, 0.5], [0.65, 0.5, 0.5]])
    amplitude = options.get("amplitude", 10.0)  # Pa
    sigma = options.get("gauss_width", 5) * max(grid.dx)  # m
    # The pressure lies on the grid points.
    x1, x2, x3 = jnp.meshgrid(*coordinates(grid), indexing="ij")
    state = zeros_state(grid, equations.fields)
    for c1, c2, c3 in centers:
        # The plain distance, not the periodic one: the pulses stay away from the
        # faces of the box.
        r2 = (x1 - c1) ** 2 + (x2 - c2) ** 2 + (x3 - c3) ** 2
        state["pressure"] = state["pressure"] + amplitude * jnp.exp(-r2 / sigma**2)
    return state
