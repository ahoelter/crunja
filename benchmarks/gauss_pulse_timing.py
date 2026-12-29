"""Time the time loop of crunja for the Gaussian pulse on the available device.

    python benchmarks/gauss_pulse_timing.py --n 128 --steps 50 --precision single

The loop runs twice and the second run is timed, so the time to compile is left out.
The result is given in million grid-point updates per second: points times steps
divided by the time.
"""

import argparse
import time

import jax

from crunja.simulation import advance, build


def main() -> None:
    """Build the case, run the loop twice and print the time of the second run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=128, help="points per direction")
    parser.add_argument("--steps", type=int, default=50, help="time steps timed")
    parser.add_argument("--precision", choices=["single", "double"], default="single")
    arguments = parser.parse_args()
    n = arguments.n
    sim = build(
        {
            "equations": {"name": "linear_acoustic_p_u"},
            "geometry": {"n": [n, n, n], "x_min": [0, 0, 0], "x_max": [1, 1, 1]},
            "discretization": {
                "diff": "explicit_central_o6",
                "time": "rk4",
                "precision": arguments.precision,
            },
            "filter": {"name": "explicit_central_o6"},
            "time": {"steps": arguments.steps, "cfl": 0.5},
            "initial_condition": {"name": "gauss_pulse", "gauss_width": n / 10},
        }
    )
    state = sim.initial_state
    for _ in range(2):  # the first run compiles the loop
        start = time.perf_counter()
        result = advance(sim.step, state, sim.params, 1, arguments.steps)
        jax.block_until_ready(result)
        seconds = time.perf_counter() - start
        del result  # not kept in memory during the second run
    updates = n**3 * arguments.steps / seconds / 1e6
    device = jax.devices()[0]
    print(f"device: {device.platform} ({device.device_kind})")
    print(f"precision: {arguments.precision}")
    print(f"grid: {n} x {n} x {n}")
    print(f"steps: {arguments.steps}")
    print(f"seconds: {seconds:.3f}")
    print(f"million grid-point updates per second: {updates:.1f}")


if __name__ == "__main__":
    main()
