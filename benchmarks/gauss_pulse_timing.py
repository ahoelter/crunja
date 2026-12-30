"""Time the time loop of crunja for the Gaussian pulse on the available device.

    python benchmarks/gauss_pulse_timing.py --n 128 --steps 50 --precision single

The loop runs once to compile it and is then timed ``--repeats`` times; the fastest run
counts. The result is given in million grid-point updates per second: points times steps
divided by the time.

With ``--output results.jsonl`` the result is also appended to that file as one line of
JSON. Besides the settings of the run and the versions it holds:

- ``commit``: the commit of the clone, with ``-dirty`` if tracked files were changed;
  ``null`` outside a clone. Write the results outside the clone, or they change it.
- ``cpu_threads``: the CPU threads the process may use.
- ``seconds``: the time of each timed run in s.
- ``peak_memory_bytes``, ``memory_limit_bytes``: on a GPU, the most memory that JAX had
  in use since the start, and the memory it may use; ``null`` on a CPU. A grid can fail
  below the limit, because the memory is needed in large blocks.
"""

import argparse
import datetime
import json
import os
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import jax

import crunja
from crunja.simulation import advance, build


def commit() -> str | None:
    """Return the commit of the clone, or None without git or outside a clone."""
    repository = Path(__file__).resolve().parents[1]
    # git would otherwise find a repository that holds this folder.
    if not (repository / ".git").exists():
        return None
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        done = subprocess.run(command, cwd=repository, capture_output=True, text=True)
    except FileNotFoundError:  # git is not installed
        return None
    return done.stdout.strip() or None


def cpu_threads() -> int:
    """Return the number of CPU threads this process may use."""
    if hasattr(os, "sched_getaffinity"):  # Linux: respects the limits of a job
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def measure(arguments: argparse.Namespace) -> dict[str, Any]:
    """Build the case, time the loop, print the result and return it for the file."""
    n = arguments.n
    code = commit()  # before the runs: the clone may change during a long one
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
    times = []
    for _ in range(1 + arguments.repeats):
        start = time.perf_counter()
        result = advance(sim.step, state, sim.params, 1, arguments.steps)
        jax.block_until_ready(result)
        times.append(time.perf_counter() - start)
        del result  # not kept in memory during the next run
    times = times[1:]  # the first run compiles the loop
    updates = n**3 * arguments.steps / min(times) / 1e6
    device = jax.devices()[0]
    print(f"device: {device.platform} ({device.device_kind})")
    print(f"precision: {arguments.precision}")
    print(f"grid: {n} x {n} x {n}")
    print(f"steps: {arguments.steps}")
    print(f"seconds: {min(times):.3f}")
    print(f"million grid-point updates per second: {updates:.1f}")

    memory = device.memory_stats() or {}  # JAX counts it on a GPU, not on a CPU
    return {
        "code": "crunja",
        "version": crunja.__version__,
        "commit": code,
        "jax": jax.__version__,
        "date": datetime.date.today().isoformat(),
        "label": arguments.label,
        "platform": device.platform,
        "device": device.device_kind,
        "cpu_threads": cpu_threads(),
        "precision": arguments.precision,
        "n": [n, n, n],
        "steps": arguments.steps,
        "seconds": times,
        "million_updates_per_second": updates,
        "peak_memory_bytes": memory.get("peak_bytes_in_use"),
        "memory_limit_bytes": memory.get("bytes_limit"),
    }


def main() -> None:
    """Read the options, measure and append the result to the file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=128, help="points per direction")
    parser.add_argument("--steps", type=int, default=50, help="time steps timed")
    parser.add_argument("--precision", choices=["single", "double"], default="single")
    parser.add_argument("--repeats", type=int, default=3, help="number of timed runs")
    parser.add_argument("--label", help="name of the hardware, stored in the file")
    parser.add_argument("--output", type=Path, help="file the result is appended to")
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("--repeats must be at least 1")
    # Opened before the measurement, so that a wrong path does not lose the result.
    output = arguments.output.open("a") if arguments.output else nullcontext()
    with output as file:
        line = measure(arguments)
        if file is not None:
            file.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
