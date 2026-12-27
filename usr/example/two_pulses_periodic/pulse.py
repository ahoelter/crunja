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
    sigma = gauss_width · dx. In a 2D run, distance and spacing are taken over the
    directions with more than one point. The options are read with defaults, so a run
    stores every value it used.
    """
    centers = options.get("centers", [[0.35, 0.5, 0.5], [0.65, 0.5, 0.5]])
    amplitude = options.get("amplitude", 10.0)  # Pa
    # In a 2D run, dx of the direction with one point is the length of the box.
    active = [axis for axis in range(3) if grid.active[axis]]
    dx = max(grid.dx[axis] for axis in active)
    sigma = options.get("gauss_width", 5) * dx  # m
    # The pressure lies on the grid points.
    x = jnp.meshgrid(*coordinates(grid), indexing="ij")
    state = zeros_state(grid, equations.fields)
    for center in centers:
        # The plain distance, not the periodic one: the pulses stay away from the
        # faces of the box.
        r2 = sum((x[axis] - center[axis]) ** 2 for axis in active)
        state["pressure"] = state["pressure"] + amplitude * jnp.exp(-r2 / sigma**2)
    return state
