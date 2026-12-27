"""The compiled time loop and the run of a whole case.

:func:`run` computes a whole case, from its settings to the output in the run folder.
:func:`advance` computes a number of steps from Python, for example to take gradients;
``run`` does not call it, but both use the same compiled loop. The step in this loop
comes from :func:`build`, see :mod:`crunja.assembly`.
"""

import contextlib
import functools
import logging
import operator
import os
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from crunja import registry
from crunja.assembly import Simulation, Step, build
from crunja.io import OutputFormat, stored_field_names
from crunja.settings import IOSettings, Settings, SettingsError
from crunja.state import Params, State
from crunja.summary import describe

__all__ = [
    "NotFiniteError",
    "OutputExistsError",
    "OutputReplacedError",
    "Simulation",
    "Step",
    "advance",
    "build",
    "run",
]

logger = logging.getLogger("crunja")

# Calls of the time stepper timed before the first step of a run.
_TIMED_CALLS = 5


# --- errors ---------------------------------------------------------------------------


class NotFiniteError(FloatingPointError):
    """Raised when a run stops because a field has a value that is NaN or infinite."""


class OutputExistsError(FileExistsError):
    """Raised when a run would replace the output of another run and must not."""


class OutputReplacedError(RuntimeError):
    """Raised when a run stops because its output file is no longer the one it made."""


# --- advance --------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _compiled_loop(step: Step, n_steps: int) -> jax.stages.Wrapped:
    """Return the compiled loop of ``n_steps`` steps of a step function.

    JAX compiles again for every new function object, and each call here makes a new
    ``loop``. The cache returns the loop made before, so it is compiled only once. It is
    small on purpose: a compiled loop keeps its step function alive, and with it the
    grid and the blocks of a run. A run needs at most four entries.
    """

    @jax.jit
    def loop(state: State, params: Params, first_step: jax.Array) -> State:
        # lax.scan is the compiled form of
        #     for n in numbers: state = step(state, params, n)
        # The None stands for a result per step, which is not kept.
        def body(state: State, n: jax.Array) -> tuple[State, None]:
            return step(state, params, n), None

        # The numbers of the steps: first_step, first_step + 1, ... Their count n_steps
        # is fixed when the loop is compiled, like the size of every array.
        numbers = first_step + jnp.arange(n_steps, dtype=jnp.int32)
        state, _ = lax.scan(body, state, numbers)
        return state

    return loop


def advance(
    step: Step, state: State, params: Params, first_step: int, n_steps: int
) -> State:
    """Advance the state by a number of steps in one compiled loop.

    Parameters
    ----------
    step : Step
        The step function of a :class:`Simulation`.
    state : State
        The state before step ``first_step``.
    params : Params
        The parameters of the equations.
    first_step : int
        The number of the first step; the steps of a run count from 1.
    n_steps : int
        The number of steps, >= 0.

    Returns
    -------
    State
        The state after step ``first_step + n_steps - 1``.

    Raises
    ------
    ValueError
        If ``first_step`` or ``n_steps`` is not an integer, or ``n_steps`` is
        negative.

    Notes
    -----
    The loop is compiled once per step function and ``n_steps``; ``first_step``,
    the state and the parameters may change between calls without compiling again.
    The compiled loops of the 16 most recent combinations are kept.

    The loop can be differentiated in reverse mode, for example with ``jax.grad``
    with respect to the parameters or the state; the memory this needs grows in
    proportion to ``n_steps``.
    """
    try:
        if isinstance(n_steps, bool) or isinstance(first_step, bool):
            raise TypeError
        n_steps, first_step = operator.index(n_steps), operator.index(first_step)
    except TypeError:
        raise ValueError(
            "first_step and n_steps must be integers, "
            f"not {first_step!r} and {n_steps!r}"
        ) from None
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, not {n_steps!r}")
    # A fixed integer type, so that every first_step uses the same compiled loop.
    return _compiled_loop(step, n_steps)(
        state, params, jnp.asarray(first_step, jnp.int32)
    )


# --- run ------------------------------------------------------------------------------


def _output_format(name: str) -> OutputFormat:
    """Return the output format the settings name."""
    try:
        block = registry.get("io", name)
    except registry.UnknownBlockError as err:
        raise SettingsError(f"io.format: {err}") from err
    if not isinstance(block, OutputFormat):
        raise SettingsError(
            f"io.format: the block {name!r} is not an OutputFormat, but "
            f"{type(block).__name__}"
        )
    return block


def _output_error(folder: Path, err: OSError) -> SettingsError:
    """Return the error of a run that cannot write into its folder."""
    reason = os.strerror(err.errno) if err.errno else err
    return SettingsError(f"io.directory: cannot write to {str(folder)!r}: {reason}")


def _output_folder(output: OutputFormat, io: IOSettings) -> Path:
    """Return the folder of the output, made if needed.

    It is an error if the run may not write there or may not replace the output that is
    there. This comes before the loops are compiled, so such a run stops at once.
    """
    folder = Path(os.path.expanduser(io.directory))
    file = folder / output.file_name
    try:
        refused = file.exists() and not io.overwrite
        if not refused:
            folder.mkdir(parents=True, exist_ok=True)
            # Try to write: this makes an empty folder and removes it again.
            with tempfile.TemporaryDirectory(prefix=".crunja-", dir=folder):
                pass
    except OSError as err:
        raise _output_error(folder, err) from err
    if refused:
        raise _output_exists(file)
    return folder


def _output_exists(file: Path) -> OutputExistsError:
    return OutputExistsError(
        f"{str(file)!r} exists and io.overwrite is false; choose another io.directory "
        "or remove the file"
    )


class _OwnFile:
    """The output file of a run, told apart from a file that took its place.

    A second run in the same folder replaces the file. Without a check the first run
    would add its snapshots to the output of the second one, without any sign of it.

    A file is known by its device and its inode number: writing into it keeps them, a
    new file under the same name has others. The run holds its file open, because the
    system may give the number of a removed file to a new one, but not while it is open.
    """

    def __init__(self, file: Path) -> None:
        self.file = file
        self._descriptor: int | None = None

    def hold(self, path: Path) -> None:
        """Open the file the run has made, before or after it moves to its place."""
        with contextlib.suppress(FileNotFoundError):  # a format may make no file
            self._descriptor = os.open(path, os.O_RDONLY)

    def close(self) -> None:
        """Close the file; a failure here must not hide the error that ended the run."""
        descriptor, self._descriptor = self._descriptor, None
        if descriptor is not None:
            with contextlib.suppress(OSError):
                os.close(descriptor)

    def check(self, step: int) -> None:
        """Stop the run after ``step`` steps if its file was replaced or removed.

        If the system cannot tell, for example because the folder may no longer be
        searched, its ``OSError`` is raised as it is.
        """
        if self._descriptor is None:
            return
        try:
            now = self.file.stat()
        except (FileNotFoundError, NotADirectoryError):
            what = "was removed"
        else:
            if os.path.samestat(os.fstat(self._descriptor), now):
                return
            what = "was replaced, probably by another run"
        raise OutputReplacedError(
            f"the output file {str(self.file)!r} {what}; this run stops after step "
            f"{step}. Give each run an io.directory of its own"
        )


def _start_output(
    output: OutputFormat, sim: Simulation, folder: Path, state: State, own: _OwnFile
) -> None:
    """Make the output file with the initial state; it replaces that of an earlier run.

    ``own`` holds the file from the moment it is made.
    """

    def create(run_dir: str | Path) -> None:
        info = {"dt": sim.dt, "cfl": sim.cfl}
        output.create(run_dir, sim.settings, sim.grid, sim.fields, info)

    file = own.file
    try:
        if not file.exists():
            create(folder)  # refuses a file that has been made since the line above
            own.hold(file)
            output.append(folder, state, 0.0, 0)
            return
        if not sim.settings.io.overwrite:  # it was made while this run was compiled
            raise _output_exists(file)
        logger.info("replacing the output of an earlier run, %s", file)
        # The new file is made next to the old one and takes its place when it holds the
        # initial state, so an error in between does not cost the earlier result.
        with tempfile.TemporaryDirectory(prefix=".crunja-", dir=folder) as new:
            create(new)
            output.append(new, state, 0.0, 0)
            made = Path(new) / output.file_name
            own.hold(made)
            made.replace(file)
    except OutputExistsError:
        raise
    except FileExistsError as err:
        raise OutputExistsError(
            f"another run has just made {str(file)!r}, or it is a link to a missing "
            "file; give each run an io.directory of its own"
        ) from err
    except OSError as err:
        raise _output_error(folder, err) from err


# The check runs on the device: only one true or false per field is copied back, not the
# fields.
@jax.jit
def _all_finite(state: State) -> dict[str, jax.Array]:
    """Tell for each field whether all its values are finite."""
    return {name: jnp.isfinite(field).all() for name, field in state.items()}


def _not_finite(state: State) -> str:
    """Return the names of the fields with a value that is NaN or infinite."""
    finite = jax.device_get(_all_finite(state))
    return ", ".join(name for name in state if not finite[name])


def _blocks(steps: int, io: IOSettings) -> Iterator[tuple[int, bool]]:
    """Yield the stretches of a run: their steps, and whether a snapshot follows.

    A stretch is a number of steps computed by one call of a compiled loop; stretches of
    the same length use the same loop, compiled once. A stretch ends at the next
    progress message or the next snapshot.
    """
    done = last_snapshot = 0
    while done < steps:
        next_snapshot = min(last_snapshot + io.snapshot_every, steps)
        n_steps = min(io.progress_every, next_snapshot - done)
        done += n_steps
        if done == next_snapshot:
            last_snapshot = done
        yield n_steps, done == next_snapshot


def _duration(seconds: float) -> str:
    """Return a duration as text, in s or in larger units.

    Below a minute in s with three significant digits, else in whole minutes and
    seconds, hours and minutes, or days and hours.
    """
    if seconds < 59.5:
        return f"{seconds:.3g} s"
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {rest:02d} s"
    hours, rest = divmod(round(seconds / 60), 60)
    if hours < 24:
        return f"{hours} h {rest:02d} min"
    days, rest = divmod(round(seconds / 3600), 24)
    return f"{days} d {rest:02d} h"


def _step_line(
    done: int,
    steps: int,
    dt: float,
    block_steps: int,
    block_seconds: float,
    elapsed: float,
) -> str:
    """Return the progress line after a stretch of steps.

    The time per step is that of the stretch. The time left assumes that the steps
    still to come take as long as those done, with their output: ``elapsed`` is the
    time since the first step.
    """
    per_step = block_seconds / block_steps
    line = f"step {done} of {steps}, t = {done * dt:.6g} s, {per_step:.3g} s / step"
    if done < steps:
        line += f", {_duration(elapsed / done * (steps - done))} left"
    return line


def _stepper_line(calls: int, seconds: float) -> str:
    """Return the line with the time per call of the time stepper."""
    return (
        f"time stepper: {seconds / calls:.3g} s / call, measured before the first step"
    )


def _total_line(steps: int, seconds: float) -> str:
    """Return the last line of a run: its steps, their time and the time per step."""
    return f"{steps} steps in {_duration(seconds)}, {seconds / steps:.3g} s / step"


def run(
    settings: Settings | str | os.PathLike[str] | Mapping[str, Any], **blocks: Any
) -> Path:
    """Run a case and write its snapshots to the run folder.

    The snapshots are the initial state, the state after every
    ``io.snapshot_every`` steps and the state after the last step.

    Parameters
    ----------
    settings : Settings, path or Mapping
        The settings, already loaded, or a settings file or mapping for
        :func:`crunja.load_settings`.
    **blocks
        Building blocks that replace the ones the settings name, as for
        :func:`build`. The output names them by their Python names and does not hold
        their code; to repeat the run from its stored settings, pass them again.

    Returns
    -------
    pathlib.Path
        The run folder, ``io.directory``; :func:`crunja.read` reads it.

    Raises
    ------
    SettingsError
        If the settings are invalid or name an unknown block, output format or field,
        if the time step is refused, or if the output cannot be started in the run
        folder.
    TypeError, ValueError
        If a block is passed under an unknown keyword or does not do what a block of
        its kind must; see :func:`build`.
    RuntimeError
        If a file of the case folder ends Python; see :func:`build`.
    OutputExistsError
        A ``FileExistsError``: if the folder holds the output of an earlier run and
        ``io.overwrite`` is false, or if another run makes its output there at the same
        moment. Otherwise that output is replaced; other files in the
        folder stay.
    OutputReplacedError
        A ``RuntimeError``: if the output file was replaced, for example by a second run
        in the same folder, or removed while the run was going. The new file is left as
        it is.
    NotFiniteError
        A ``FloatingPointError``: if a field has a value that is NaN or infinite. The
        fields are checked every ``io.progress_every`` steps and before each snapshot is
        written, so the snapshots up to then are kept.

    Notes
    -----
    The summary of the run, see :func:`crunja.describe`, is logged first.

    The steps run in stretches of ``io.progress_every`` steps, each one call of a
    compiled loop; a stretch ends earlier where a snapshot is due. The loops are
    compiled before the first step, and the time this takes is logged. Then the time
    stepper alone, without the filter, runs over the first five steps (fewer if the run
    has fewer) from the initial state, once to warm up and once timed; the results are
    dropped, and the time per call is logged, once. The building blocks should therefore
    have no side effects. After each stretch the fields are checked and the progress is
    logged, at level INFO of the logger ``crunja``: the step, the time, the wall time
    per step in the stretch (with the check of the fields after it) and the time left.
    The last line gives the wall time of all steps.

    An earlier output is replaced just before the first step, when the loops have been
    compiled and the new file holds the initial state.
    """
    sim = build(settings, **blocks)
    for line in describe(sim).split("\n"):
        logger.info("%s", line)
    output = _output_format(sim.settings.io.format)
    stored_field_names(sim.settings, sim.fields)  # refuses an unknown name at once
    state = sim.initial_state
    if names := _not_finite(state):
        raise NotFiniteError(
            f"the initial state has values that are not finite in {names}"
        )
    folder = _output_folder(output, sim.settings.io)

    # --- before the first step: compile, and time the time stepper ---
    steps, io = sim.settings.time.steps, sim.settings.io
    # The loop of every length that occurs is compiled first, so that no time per step
    # includes compiling. JAX would compile at the first call; lower(...).compile()
    # does it now, for arrays of these shapes and types.
    start = time.perf_counter()
    first = jnp.asarray(1, jnp.int32)
    loops = {
        n: _compiled_loop(sim.step, n).lower(state, sim.params, first).compile()
        for n in sorted({n for n, _ in _blocks(steps, io)})
    }
    # The time stepper alone, as one loop over the first steps: compared with the time
    # per step, it shows roughly what the filter and the check of the fields add.
    calls = min(_TIMED_CALLS, steps)
    stepper_loop = (
        _compiled_loop(sim.stepper_call, calls)
        .lower(state, sim.params, first)
        .compile()
    )
    logger.info("compiled in %s", _duration(time.perf_counter() - start))
    # Run once to warm up, then timed; the results are dropped. JAX returns before the
    # computation is done, and block_until_ready waits for its end.
    jax.block_until_ready(stepper_loop(state, sim.params, first))
    start = time.perf_counter()
    jax.block_until_ready(stepper_loop(state, sim.params, first))
    logger.info("%s", _stepper_line(calls, time.perf_counter() - start))
    del stepper_loop

    # The run holds its output file open until it ends, see _OwnFile.
    with contextlib.closing(_OwnFile(folder / output.file_name)) as own:
        # Only now, just before the first step, does an earlier output give way: an
        # error while compiling must not cost it.
        _start_output(output, sim, folder, state, own)
        # The initial state is stored; without this it would stay in memory.
        sim = sim._replace(initial_state={})

        # --- main loop: the time steps, one call of a compiled loop per stretch ---
        done = last_snapshot = 0
        start = time.perf_counter()
        for n_steps, snapshot in _blocks(steps, io):
            # One stretch: n_steps time steps from step done + 1, by the loop of that
            # length compiled above.
            block_start = time.perf_counter()
            state = loops[n_steps](state, sim.params, jnp.asarray(done + 1, jnp.int32))
            # Check the fields; this waits for the device, so the measured time is
            # complete.
            names = _not_finite(state)
            block_seconds = time.perf_counter() - block_start
            if names:
                # Stop the run; the snapshots written so far are kept.
                key = "time.dt" if sim.settings.time.cfl is None else "time.cfl"
                raise NotFiniteError(
                    f"values are not finite at step {done + n_steps} in {names}; they "
                    f"arose after step {done}, and the last snapshot kept is that of "
                    f"step {last_snapshot} in {str(folder)!r}. If the run is unstable, "
                    f"reduce {key} (CFL number {sim.cfl:.4g}), use a filter or improve "
                    "the setup and the code."
                )
            done += n_steps
            own.check(done)
            # Write the snapshot if one is due after this stretch.
            if snapshot:
                output.append(folder, state, done * sim.dt, done)
                last_snapshot = done
            # Progress line: the time per step of this stretch, and the time left.
            elapsed = time.perf_counter() - start
            logger.info(
                "%s",
                _step_line(done, steps, sim.dt, n_steps, block_seconds, elapsed),
            )
        # --- end of the main loop ---
        logger.info("%s", _total_line(steps, time.perf_counter() - start))
    return folder
