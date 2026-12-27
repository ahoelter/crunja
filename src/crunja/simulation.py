"""Assembly of a run and its compiled time loop.

:func:`build` turns settings into a :class:`Simulation`: the grid, the building
blocks named in the settings, the initial state, the time step and the function that
advances the state by one step. :func:`run` computes a whole case, from its settings
to the output in the run folder. :func:`advance` computes a number of steps from
Python, for example to take gradients; ``run`` does not call it, but both use the same
compiled loop.

The way from a settings file to a run::

    settings -> grid -> edge-layer filler
    edge-layer filler -> derivative -> right-hand side
    edge-layer filler -> filter
    right-hand side, time stepper, filter -> step -> compiled loop

JAX does not run ``step`` line by line in every time step. To compile a loop it calls
``step`` with placeholders in place of the arrays (this is called tracing), records the
operations and compiles them. Checks and Python loops inside a step therefore run only
while the loop is compiled and cost nothing during the run.

As in CRUNA's ``main/computation_direct.f90``, a step is one call of the time stepper
followed by the filter in direction ``x1``, ``x2``, ``x3``, each in the steps its
interval names. Step ``n`` starts at ``(n - 1) dt``, the time of the state it gets.
CRUNA passes ``n dt`` to its time stepper for the same step; the two differ only for a
right-hand side that depends on time.

Before the run the CFL number is checked against the stability limit of the scheme.
For a right-hand side with imaginary eigenvalues, such as central differences in a
periodic box, the largest eigenvalue is ``s_max κ_max sqrt(Σ 1/dx_i²)``, with
``s_max`` the largest signal speed, ``κ_max`` the largest modified wavenumber of the
derivative stencil times ``dx`` and the sum over the active axes. The time step is
stable up to

    dt_max = σ / (s_max κ_max sqrt(Σ 1/dx_i²)),

with ``σ`` the stability limit of the time stepper on the imaginary axis. A time
step more than 5 % above ``dt_max`` is refused and one above 90 % of it gives a
warning; the limit is that of the unfiltered scheme, and the filter damps the
highest wavenumbers, so a run slightly above it can still be stable.
"""

import contextlib
import errno
import functools
import logging
import math
import operator
import os
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from crunja import registry
from crunja.case import load_case
from crunja.equations import EquationSet
from crunja.geometry import Grid, make_grid
from crunja.io import OutputFormat, stored_field_names
from crunja.settings import (
    IOSettings,
    RecordedOptions,
    Settings,
    SettingsError,
    apply_precision,
    load_settings,
)
from crunja.state import FieldSpec, Params, State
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

type Step = Callable[[State, Params, jax.Array], State]
"""Step function ``(state, params, n)`` -> the state after step ``n``; ``n`` counts
from 1, so step ``n`` starts at the time ``(n - 1) dt`` and the state after it
belongs to ``n dt``."""

# Kind of block -> the settings entry that names it. The kind io is not here: build does
# not need it, run looks it up.
_KEYS = {
    "equations": "equations.name",
    "diff": "discretisation.diff",
    "time": "discretisation.time",
    "parallelism": "parallelism.name",
    "filter": "filter.name",
    "initial_condition": "initial_condition.name",
}

# Start of the name that the settings of a run give to a block passed directly.
_DIRECT = "passed directly: "

# Calls of the time stepper timed before the first step of a run.
_TIMED_CALLS = 5

# Fractions of the stability limit of the time step: warning above, refusal above.
_WARN_ABOVE = 0.90
_REFUSE_ABOVE = 1.05


# --- errors and the assembled run -----------------------------------------------------


class NotFiniteError(FloatingPointError):
    """Raised when a run stops because a field has a value that is NaN or infinite."""


class OutputExistsError(FileExistsError):
    """Raised when a run would replace the output of another run and must not."""


class OutputReplacedError(RuntimeError):
    """Raised when a run stops because its output file is no longer the one it made."""


class Simulation(NamedTuple):
    """A run that is ready to start.

    Attributes
    ----------
    settings : Settings
        The complete settings of the run: those given, with every option the blocks
        asked for and the defaults they used. A block passed directly appears under
        its Python name, as ``passed directly: module.name``.
    grid : Grid
        The grid.
    fields : tuple of FieldSpec
        The fields of the equations.
    params : Params
        The parameters of the equations, such as the background state.
    initial_state : State
        The state the run starts from.
    dt : float
        The time step in s.
    cfl : float
        The CFL number of the run, ``s_max dt / min(dx)`` with the largest signal
        speed of the initial state and the smallest spacing of the active axes.
    step : Step
        ``step(state, params, n)``: the state after step ``n``, counted from 1. It is
        not compiled; ``advance`` and ``run`` compile a loop over it.
    stepper_call : Step
        ``stepper_call(state, params, n)``: step ``n`` of the time stepper alone,
        without the filter; ``run`` times it before the first step.
    """

    settings: Settings
    grid: Grid
    fields: tuple[FieldSpec, ...]
    params: Params
    initial_state: State
    dt: float
    cfl: float
    step: Step
    stepper_call: Step


# --- build ----------------------------------------------------------------------------


def _lookup(blocks: Mapping[str, Any], kind: str, name: str | None) -> Any:
    """Return the block passed to ``build`` or the one the settings name."""
    if kind in blocks:
        if blocks[kind] is None:
            hint = (
                "; for a run without a filter leave out the [filter] section"
                if kind == "filter"
                else ""
            )
            raise TypeError(
                f"build() got None for the block {kind!r}; pass the block itself{hint}"
            )
        return blocks[kind]
    try:
        return registry.get(kind, name)  # type: ignore[arg-type]
    except registry.UnknownBlockError as err:
        if name is not None and name.startswith(_DIRECT):
            raise SettingsError(
                f"{_KEYS[kind]}: the block of this run was {name}; pass it as "
                f"{kind}=... again"
            ) from err
        raise SettingsError(f"{_KEYS[kind]}: {err}") from err


def _block_names(settings: Settings, blocks: Mapping[str, Any]) -> dict[str, str]:
    """Return the name of each kind of block for the settings of the run.

    It is the name in the settings or, for a block passed directly, its Python name:
    the module and the name there, for an object without a name, such as a set of
    equations, those of its type. Passing the very block that is registered under the
    name in the settings changes nothing, so that name stays.
    """
    names = {
        "equations": settings.equations.name,
        "diff": settings.diff,
        "time": settings.time_stepper,
        "parallelism": settings.parallelism,
        "initial_condition": settings.initial_condition.name,
    }
    if settings.filter is not None:
        names["filter"] = settings.filter.name
    for kind, block in blocks.items():
        name = names.get(kind)
        if name in registry.available(kind) and registry.get(kind, name) is block:
            continue
        named = block if hasattr(block, "__qualname__") else type(block)
        names[kind] = f"{_DIRECT}{named.__module__}.{named.__qualname__}"
    return names


def _check_options(options: RecordedOptions, kind: str, name: str) -> None:
    """Report the given options that the block did not ask for.

    For a block named in the settings they are an error, such as a typing mistake. The
    options next to a block passed directly may belong to the block it replaces: they
    give a warning and are left out of the settings of the run.
    """
    for key in options:
        if key in options.used:
            continue
        if not name.startswith(_DIRECT):
            raise SettingsError(
                f"{kind}.{key}: unknown option; the block {name!r} asks for: "
                f"{', '.join(options.used) or 'none'}"
            )
        warnings.warn(
            f"{kind}.{key} is not used: the block passed directly did not ask for this "
            f"option ({name.removeprefix(_DIRECT)})",
            UserWarning,
            stacklevel=3,
        )


def _complete_settings(
    settings: Settings, names: Mapping[str, str], used: Mapping[str, Mapping[str, Any]]
) -> Settings:
    """Return the settings with the names of the blocks and the options they used."""
    data = {section: dict(table) for section, table in settings.resolved.items()}
    for section, options in used.items():
        data[section] = dict(options)
    if "filter" in used:
        data["filter"]["every"] = settings.filter_every
    for kind, name in names.items():
        section, key = _KEYS[kind].split(".")
        data[section][key] = name
    return load_settings(data)


def _checked_state(state: Any, equations: EquationSet, grid: Grid) -> State:
    """Return what an initial condition made, if it fits the equations and the grid."""
    names = [f.name for f in equations.fields]
    if not isinstance(state, Mapping) or set(state) != set(names):
        got = sorted(state) if isinstance(state, Mapping) else type(state).__name__
        raise ValueError(
            f"the initial condition must return the fields of the equations, "
            f"{', '.join(names)}; it returned {got}"
        )
    for name in names:
        shape, dtype = (
            getattr(state[name], "shape", None),
            getattr(state[name], "dtype", None),
        )
        if shape != grid.n or dtype != grid.dtype:
            raise ValueError(
                f"the initial condition must return arrays of shape {grid.n} and type "
                f"{grid.dtype}; {name} has shape {shape} and type {dtype}"
            )
    return {name: jnp.asarray(state[name]) for name in names}


def _time_step(
    settings: Settings, grid: Grid, s_max: float, diff_block: Any, time_block: Any
) -> tuple[float, float]:
    """Return the time step and the CFL number, after the stability check."""
    spacings = [dx for dx, active in zip(grid.dx, grid.active, strict=True) if active]
    dx_min = min(spacings)
    given = "dt" if settings.time.cfl is None else "cfl"
    value = settings.time.dt if settings.time.cfl is None else settings.time.cfl
    if value is None:  # load_settings gives exactly one of the two
        raise SettingsError("time: give exactly one of time.cfl and time.dt")
    dt = (
        value if given == "dt" else value * dx_min / s_max
    )  # dt = cfl · min(dx) / s_max
    cfl = s_max * dt / dx_min

    sigma = getattr(time_block, "imaginary_stability_limit", None)
    kappa = getattr(diff_block, "max_modified_wavenumber", None)
    for name, number in (
        ("imaginary_stability_limit of the time stepper", sigma),
        ("max_modified_wavenumber of the derivative", kappa),
    ):
        if number is not None and not (
            isinstance(number, int | float) and math.isfinite(number) and number > 0
        ):
            raise ValueError(f"the {name} must be a finite number > 0, not {number!r}")
    if sigma is None or kappa is None:
        missing = " and ".join(
            text
            for text, found in (
                ("the time stepper states no imaginary_stability_limit", sigma),
                ("the derivative states no max_modified_wavenumber", kappa),
            )
            if found is None
        )
        logger.info(
            "CFL number %.4g (dt = %.6g s); its stability is not checked: %s",
            cfl,
            dt,
            missing,
        )
        return dt, cfl

    # Largest stable time step: σ over the largest eigenvalue of the right-hand side,
    # s_max κ_max sqrt(Σ 1/dx_i²) over the active axes.
    dt_max = sigma / (s_max * kappa * math.sqrt(sum(1 / dx**2 for dx in spacings)))
    cfl_max = s_max * dt_max / dx_min
    logger.info(
        "CFL number %.4g (dt = %.6g s); the scheme is stable up to %.4g",
        cfl,
        dt,
        cfl_max,
    )
    if dt > _REFUSE_ABOVE * dt_max:
        largest = (
            f"CFL number is {cfl_max:.3f}"
            if given == "cfl"
            else f"time step is {dt_max:.6g} s (CFL number {cfl_max:.3f})"
        )
        raise SettingsError(
            f"time.{given}: {value!r} is above the stability limit of the scheme "
            f"(CFL number {cfl:.4g}); the largest stable {largest}"
        )
    if dt > _WARN_ABOVE * dt_max:
        warnings.warn(
            f"the run is at the stability limit of the scheme: CFL number {cfl:.4g}, "
            f"stable up to {cfl_max:.4g}",
            UserWarning,
            stacklevel=3,
        )
    return dt, cfl


def _make_step(
    stepper: Any,
    rhs: Any,
    filter_: Any,
    every: tuple[int, int, int],
    grid: Grid,
    dt: float,
) -> tuple[Step, Step]:
    """Make the step function and the call of the time stepper in it.

    The first advances the state by one step; the second makes only the call of the
    time stepper, without the filter.

    The grid, ``dt`` and the blocks are constants of the compiled step; to change them,
    build again. Its inputs are ``state``, ``params`` and ``n``. The time is computed
    from ``n``, not summed up over the steps, so rounding errors do not add up.
    """
    dtype = grid.dtype
    # Directions the filter acts in at all: interval > 0 and more than one point.
    filtered = [
        (axis, every[axis])
        for axis in range(3)
        if filter_ is not None and every[axis] > 0 and grid.active[axis]
    ]

    def stepper_call(state: State, params: Params, n: jax.Array) -> State:
        n = jnp.asarray(n)
        # Step n starts at t = (n - 1) dt, the time of the state it gets: the first
        # step starts at t = 0. CRUNA passes n dt to its time stepper for the same
        # step, so a time-dependent right-hand side (a source) is one dt later here.
        t = (n - 1).astype(dtype) * dt
        return stepper(rhs, state, params, t, dt)

    def step(state: State, params: Params, n: jax.Array) -> State:
        n = jnp.asarray(n)
        state = stepper_call(state, params, n)
        if filtered:
            # Finish the time step before the filter reads it. Otherwise, on a CPU, XLA
            # (the compiler behind JAX) merges the last update of the time stepper into
            # the filter stencil and computes it again for every point the stencil
            # reads; the step can then take several times as long. The results differ
            # only by rounding.
            state = lax.optimization_barrier(state)
        # Then the filter in direction x1, x2, x3, each when n is a multiple of its
        # interval.
        for axis, interval in filtered:
            # Filter every field in the direction of this pass.
            def apply(s: State, axis: int = axis) -> State:
                return jax.tree.map(lambda f: filter_(f, axis), s)

            if interval == 1:
                state = apply(state)
            else:
                # n is known only while the compiled loop runs, so a Python if cannot
                # test it; lax.cond makes this choice during the run.
                state = lax.cond(n % interval == 0, apply, lambda s: s, state)
        return state

    return step, stepper_call


def _check_step(step: Step, state: State, params: Params) -> None:
    """Refuse a step that does not return the fields as it got them.

    The time loop needs the same names, shapes and types after every step; a time
    stepper or filter that changes them would fail inside the compiled loop with a
    message that does not name the cause.
    """
    # eval_shape finds the shapes and types of the result without computing it.
    after = jax.eval_shape(step, state, params, jnp.asarray(1, jnp.int32))
    if not isinstance(after, Mapping) or set(after) != set(state):
        got = sorted(after) if isinstance(after, Mapping) else type(after).__name__
        raise ValueError(
            f"one step must return the fields {', '.join(sorted(state))}; the time "
            f"stepper or the filter returned {got}"
        )
    for name, before in state.items():
        if after[name].shape != before.shape or after[name].dtype != before.dtype:
            raise ValueError(
                f"one step must keep the shape and type of every field; {name} has "
                f"shape {before.shape} and type {before.dtype} before the step, "
                f"{after[name].shape} and {after[name].dtype} after it; check the "
                "time stepper and the filter"
            )


def build(
    settings: Settings | str | os.PathLike[str] | Mapping[str, Any], **blocks: Any
) -> Simulation:
    """Assemble a run from its settings.

    Parameters
    ----------
    settings : Settings, path or Mapping
        The settings, already loaded, or a settings file or mapping for
        :func:`crunja.load_settings`.
    **blocks
        Building blocks that replace the ones the settings name, one keyword per
        kind: ``equations``, ``diff``, ``filter``, ``time``, ``initial_condition``
        and ``parallelism``. Each holds the block itself, as it would be registered.
        A ``filter`` block for settings without a ``[filter]`` section gets no
        options and acts in every step and direction. In the settings of the run the
        Python name of the block replaces the name given there.

    Returns
    -------
    Simulation
        The grid, the fields, the parameters, the initial state, the time step, the
        CFL number and the step function.

    Raises
    ------
    SettingsError
        If the settings are invalid, name a case folder that cannot be loaded or a
        block that is not registered, give a grid without an axis of more than one
        point or too small for the stencils, or a time step more than 5 % above the
        stability limit of the scheme; if they give an option that the block they
        name does not ask for, or lack one that it requires; or if the default of an
        option cannot be stored.
    TypeError
        If a keyword is not one of the kinds above, or ``equations`` is not an
        :class:`crunja.equations.EquationSet`.
    ValueError
        If the initial condition does not return the fields of the equations as
        arrays of the grid's shape and type, if one step does not keep the names,
        shapes and types of the fields, if a block states a stability limit or
        a modified wavenumber that is not a finite number > 0, or if a block asks for
        one option with two different defaults or for ``name`` (a filter also for
        ``every``), which is not an option.
    RuntimeError
        If a file of the case folder ends Python, for example with ``sys.exit()``.

    Warns
    -----
    UserWarning
        If the time step is above 90 % of the stability limit of the scheme, or if a
        block passed directly does not ask for an option given in its section.

    Notes
    -----
    The precision of the settings is applied first; ``"double"`` turns on JAX's
    64-bit switch. Then the Python files of the case folder are run, if the settings
    name one, see :mod:`crunja.case`; an error in such a file is raised as it is.

    The CFL number and the stability limit are logged at level INFO of the logger
    ``crunja``, which shows them only if logging is configured. The stability limit is
    only checked if the time stepper states its ``imaginary_stability_limit`` and the
    derivative its ``max_modified_wavenumber``. It is the limit of the unfiltered
    scheme in a periodic box for the signal speed of the initial state.
    """
    unknown = sorted(set(blocks) - set(_KEYS))
    if unknown:
        raise TypeError(
            f"build() got unknown block keywords: {', '.join(unknown)}; "
            f"valid keywords: {', '.join(_KEYS)}"
        )
    if not isinstance(settings, Settings):
        settings = load_settings(settings)
    # First of all: the 64-bit switch must be set before any array is made.
    dtype = apply_precision(settings.precision)
    grid = make_grid(settings.geometry, dtype)
    if not any(grid.active):
        raise SettingsError(
            f"geometry.n: {grid.n} has no axis with more than one grid point"
        )
    if settings.case_folder is not None:
        load_case(settings.case_folder)  # registers the blocks of the case

    names = _block_names(settings, blocks)
    # The options of each block, recorded as the block asks for them.
    used: dict[str, dict[str, Any]] = {}

    equations = _lookup(blocks, "equations", settings.equations.name)
    if not isinstance(equations, EquationSet):
        got = f"is not an EquationSet, but {type(equations).__name__}"
        if "equations" in blocks:
            raise TypeError(f"the block passed to build() as 'equations' {got}")
        raise SettingsError(
            f"equations.name: the block {settings.equations.name!r} {got}"
        )
    # No set of equations takes options yet, so every given one is left over.
    options = RecordedOptions(settings.equations.options, "equations")
    _check_options(options, "equations", names["equations"])
    used["equations"] = options.used
    diff_block = _lookup(blocks, "diff", settings.diff)
    stepper = _lookup(blocks, "time", settings.time_stepper)
    make_fill_edge = _lookup(blocks, "parallelism", settings.parallelism)
    initial_condition = _lookup(
        blocks, "initial_condition", settings.initial_condition.name
    )
    fill_edge = make_fill_edge(grid)
    diff = diff_block(grid, fill_edge)
    filter_ = None
    filter_options = None
    if settings.filter is not None or "filter" in blocks:
        spec = settings.filter
        make_filter = _lookup(blocks, "filter", None if spec is None else spec.name)
        filter_options = RecordedOptions(
            {} if spec is None else spec.options, "filter", ("name", "every")
        )
        filter_ = make_filter(filter_options, grid, fill_edge)

    params = equations.make_params(settings.material, grid)
    rhs = equations.make_rhs(grid, diff)
    options = RecordedOptions(settings.initial_condition.options, "initial_condition")
    state = initial_condition(grid, equations, params, options)
    _check_options(options, "initial_condition", names["initial_condition"])
    used["initial_condition"] = options.used
    state = _checked_state(state, equations, grid)

    s_max = float(equations.max_signal_speed(state, params))
    if not math.isfinite(s_max) or s_max <= 0:
        raise ValueError(
            f"the equations give a largest signal speed of {s_max!r} for the initial "
            "state; it must be a finite number > 0"
        )
    dt, cfl = _time_step(settings, grid, s_max, diff_block, stepper)
    step, stepper_call = _make_step(
        stepper, rhs, filter_, settings.filter_every, grid, dt
    )
    _check_step(step, state, params)
    if filter_options is not None:
        # A filter may read an option as late as when the step is called; _check_step
        # has traced the step by now.
        _check_options(filter_options, "filter", names["filter"])
        filter_options.close()
        used["filter"] = filter_options.used
    return Simulation(
        settings=_complete_settings(settings, names, used),
        grid=grid,
        fields=tuple(equations.fields),
        params=params,
        initial_state=state,
        dt=dt,
        cfl=cfl,
        step=step,
        stepper_call=stepper_call,
    )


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
            if self._is_own(now):
                return
            what = "was replaced, probably by another run"
        raise OutputReplacedError(
            f"the output file {str(self.file)!r} {what}; this run stops after step "
            f"{step}. Give each run an io.directory of its own"
        )

    def _is_own(self, status: os.stat_result) -> bool:
        assert self._descriptor is not None
        try:
            return os.path.samestat(os.fstat(self._descriptor), status)
        except OSError as err:
            if err.errno != errno.ESTALE:
                raise
            return False  # a network file system no longer knows a removed file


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
