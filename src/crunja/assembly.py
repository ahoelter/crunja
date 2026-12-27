"""Assembly of a run: from its settings to the function that computes one time step.

:func:`build` turns settings into a :class:`Simulation`: the grid, the building
blocks named in the settings, the initial state, the time step and the function that
advances the state by one step::

    settings -> grid -> edge-layer filler
    edge-layer filler -> derivative -> right-hand side
    edge-layer filler -> filter
    right-hand side, time stepper, filter -> step

:mod:`crunja.simulation` compiles a loop over this step and runs it.

JAX does not run ``step`` line by line in every time step. When that loop is compiled,
JAX calls ``step`` with placeholders in place of the arrays (this is called tracing),
records the operations and compiles them. Checks and Python loops inside a step
therefore run only while the loop is compiled and cost nothing during the run.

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

import logging
import math
import os
import warnings
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from crunja import registry
from crunja._checks import as_float
from crunja.case import load_case
from crunja.equations import EquationSet
from crunja.geometry import Grid, make_grid
from crunja.settings import (
    RecordedOptions,
    Settings,
    SettingsError,
    apply_precision,
    load_settings,
)
from crunja.state import FieldSpec, Params, State

__all__ = ["Simulation", "Step", "build"]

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

# Fractions of the stability limit of the time step: warning above, refusal above.
_WARN_ABOVE = 0.90
_REFUSE_ABOVE = 1.05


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


def _stated_number(block: Any, name: str, kind: str) -> float | None:
    """Return a number that a block states about its scheme, None if it does not."""
    stated = getattr(block, name, None)
    if stated is None:
        return None
    number = as_float(stated)
    if number is None or number <= 0:
        raise ValueError(
            f"the {name} of the {kind} must be a finite number > 0, not {stated!r}"
        )
    return number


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

    sigma = _stated_number(time_block, "imaginary_stability_limit", "time stepper")
    kappa = _stated_number(diff_block, "max_modified_wavenumber", "derivative")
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
