"""Settings of a run: loading, validation, background state and precision.

A run is described by a settings file in TOML or by a mapping with the same
structure. :func:`load_settings` checks it, fills in the defaults and returns an
immutable :class:`Settings`. Every invalid entry raises a :class:`SettingsError`
whose message starts with the key it concerns, such as ``geometry.n``.

The sections ``[equations]``, ``[initial_condition]`` and ``[filter]`` select a
building block by ``name``; their other keys are passed to the block as options
and are checked when the run is built, which also records every option the block
asks for. All other sections have a fixed set of keys, and an unknown key or section
is an error. Block names are checked against the registry when the run is built, not
here, so that blocks registered after loading count. The optional section ``[case]``
names the folder with the blocks of a research case, which is loaded when the run is
built; see :mod:`crunja.case`.
"""

import math
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

import jax
import numpy as np

__all__ = [
    "BlockSpec",
    "Geometry",
    "IOSettings",
    "Material",
    "MissingOptionError",
    "Settings",
    "SettingsError",
    "TimeSettings",
    "apply_precision",
    "check_known",
    "load_settings",
    "resolve_material",
]

RHO0_DEFAULT = 1.204
"""Default density of the background state in kg/m³ (air at 20 °C)."""

P0_DEFAULT = 101325.0
"""Default pressure of the background state in Pa."""

GAMMA_DEFAULT = 1.4
"""Default ratio of specific heats."""

AXES: tuple[str, str, str] = ("x1", "x2", "x3")
"""Names of the directions, in the order of the array axes 0, 1 and 2."""

PRECISIONS: dict[str, np.dtype[Any]] = {
    "single": np.dtype(np.float32),
    "double": np.dtype(np.float64),
}

_SECTIONS = (
    "case",
    "equations",
    "material",
    "geometry",
    "discretisation",
    "parallelism",
    "filter",
    "time",
    "initial_condition",
    "io",
)
_REQUIRED_SECTIONS = (
    "equations",
    "geometry",
    "discretisation",
    "time",
    "initial_condition",
)

# Stands for "no default given", since None can be a default.
_MISSING: Any = object()


# --- the settings of a run ------------------------------------------------------------


class SettingsError(ValueError):
    """Raised when settings are invalid; the message names the key concerned."""


class _FrozenDict(dict[str, Any]):
    """A dict that cannot be changed after it is made.

    It stays a dict so that :mod:`json` serialises it as it is.
    """

    def _refuse(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError("settings cannot be changed after loading")

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __hash__(self) -> int:  # type: ignore[override]
        """Hash by content; all values are frozen, hence hashable."""
        return hash(frozenset(self.items()))

    def __reduce__(self) -> tuple[Any, ...]:
        """Copy and pickle by passing the content to the constructor."""
        return (type(self), (dict(self),))


@dataclass(frozen=True)
class BlockSpec:
    """A building block chosen by name, with the options passed to it.

    Attributes
    ----------
    name : str
        Name under which the block is registered; in the settings of a
        :class:`crunja.Simulation`, ``passed directly: module.name`` for a block
        passed directly.
    options : Mapping[str, Any]
        All other keys of the section. From :func:`load_settings` they are the given
        ones; the settings of a :class:`crunja.Simulation` hold every option the
        block asked for, with its defaults.
    """

    name: str
    options: Mapping[str, Any]


@dataclass(frozen=True)
class Geometry:
    """A box with corners ``x_min`` and ``x_max`` and ``n`` grid points per direction.

    Attributes
    ----------
    n : tuple of int
        Number of grid points along ``x1``, ``x2`` and ``x3``, each >= 1.
    x_min, x_max : tuple of float
        Lower and upper corner of the box in m, with ``x_max > x_min`` in every
        direction.
    """

    n: tuple[int, int, int]
    x_min: tuple[float, float, float]
    x_max: tuple[float, float, float]


@dataclass(frozen=True)
class Material:
    """Background state of the medium.

    ``c0**2`` and ``gamma * p0 / rho0`` agree within a relative 1e-6.

    Attributes
    ----------
    rho0 : float
        Density in kg/m³.
    p0 : float
        Pressure in Pa.
    c0 : float
        Speed of sound in m/s.
    gamma : float
        Ratio of specific heats.
    """

    rho0: float
    p0: float
    c0: float
    gamma: float


@dataclass(frozen=True)
class TimeSettings:
    """Number of time steps and the size of a step.

    Attributes
    ----------
    steps : int
        Number of time steps, >= 1.
    dt : float or None
        Step size in s, if given.
    cfl : float or None
        CFL number, if given; then ``dt = cfl * min(dx) / s_max``, with the smallest
        spacing of the axes with more than one point and the largest signal speed
        ``s_max`` (``c0`` in linear acoustics). Exactly one of ``dt`` and ``cfl`` is
        set.
    """

    steps: int
    dt: float | None
    cfl: float | None


@dataclass(frozen=True)
class IOSettings:
    """Where and what a run writes.

    Attributes
    ----------
    format : str
        Name of the output writer.
    directory : str
        Output directory, as written; a ``~`` at its start is the home folder.
    snapshot_every : int
        Steps between two snapshots of the fields, >= 1.
    fields : tuple of str or None
        Names of the fields to write; None writes all fields.
    overwrite : bool
        Whether existing output may be replaced.
    progress_every : int
        Steps between two progress messages and checks for values that are not finite,
        >= 1, counted from the last snapshot.
    """

    format: str
    directory: str
    snapshot_every: int
    fields: tuple[str, ...] | None
    overwrite: bool
    progress_every: int


@dataclass(frozen=True)
class Settings:
    """Validated settings of a run, with all defaults filled in.

    Attributes
    ----------
    equations : BlockSpec
        The ``[equations]`` section.
    material : Material
        The ``[material]`` section, completed.
    geometry : Geometry
        The ``[geometry]`` section.
    diff, time_stepper, precision : str
        The keys ``diff``, ``time`` and ``precision`` of ``[discretisation]``; its key
        ``time`` names the scheme, the section ``[time]`` holds the steps.
    parallelism : str
        The key ``name`` of ``[parallelism]``.
    filter : BlockSpec or None
        The ``[filter]`` section without ``every``; None if there is none.
    filter_every : tuple of int
        Steps between two filter applications per direction; 0 turns the filter
        off in that direction. A single value in the settings applies to all
        three directions.
    time : TimeSettings
        The ``[time]`` section.
    initial_condition : BlockSpec
        The ``[initial_condition]`` section.
    io : IOSettings
        The ``[io]`` section.
    case_folder : str or None
        The key ``folder`` of ``[case]`` as written; None if there is no such section.
    resolved : Mapping[str, Any]
        All of the above as a JSON-serialisable mapping in the layout of the
        settings file, with the defaults of this module filled in; loading it
        again gives equal settings. Defaults of block options are known only to the
        blocks: :func:`crunja.build` adds them, see :class:`crunja.Simulation`.
    """

    equations: BlockSpec
    material: Material
    geometry: Geometry
    diff: str
    time_stepper: str
    precision: str
    parallelism: str
    filter: BlockSpec | None
    filter_every: tuple[int, int, int]
    time: TimeSettings
    initial_condition: BlockSpec
    io: IOSettings
    case_folder: str | None
    resolved: Mapping[str, Any]


# --- frozen values and the options of a block -----------------------------------------


def _fail(where: str, message: str) -> NoReturn:
    raise SettingsError(f"{where}: {message}")


def _freeze(value: Any, where: str) -> Any:
    """Copy ``value`` with tables as frozen dicts and arrays as tuples.

    NumPy scalars and arrays become Python values. Only values that JSON can
    represent are accepted, so that the settings can be written next to the
    results. ``where`` is the key of ``value``, empty for the whole settings.
    """
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                _fail(where or "settings", f"keys must be strings, not {key!r}")
        return _FrozenDict(
            {k: _freeze(v, f"{where}.{k}" if where else k) for k, v in value.items()}
        )
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, list | tuple):
        return tuple(_freeze(v, where) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        _fail(where, f"must be finite, not {value!r}")
    if value is None or isinstance(value, str | int | float):
        return value
    _fail(where, f"must be a string, number, boolean, array or table, not {value!r}")


class MissingOptionError(SettingsError, KeyError):
    """Raised when a block reads an option with ``options[key]`` that is not given."""

    def __str__(self) -> str:
        """Return the message without the quotes that KeyError adds."""
        return str(self.args[0])


class RecordedOptions(_FrozenDict):
    """The options of a block, with a record of those the block asks for.

    A block reads its options with ``options[key]`` or ``options.get(key, default)``.
    The record ``used`` holds each option asked for with the value the block got, the
    given one or its default, so a run can be stored with every value it used. Reading
    an option that is not given with ``options[key]`` raises
    :class:`MissingOptionError`: it is a required one. Looking
    at the options in another way (``in``, ``len``, iteration, ``dict(options)``)
    shows the given ones and is not recorded.

    CRUNA's ``get_parameter`` does the same: it writes the default of a missing
    parameter into the table of parameters.

    Parameters
    ----------
    given : Mapping
        The options of the section.
    section : str
        The section, for the error messages.
    taken : tuple of str
        Keys of the section that are not options of the block.

    Attributes
    ----------
    used : dict
        The options asked for so far, in this order.
    """

    def __init__(
        self, given: Mapping[str, Any], section: str, taken: tuple[str, ...] = ("name",)
    ) -> None:
        super().__init__(given)
        self.used: dict[str, Any] = {}
        self._section = section
        self._taken = taken
        self._closed = False

    def close(self) -> None:
        """End the record: from now on only options already asked for are given."""
        self._closed = True

    def _refuse_taken(self, key: str) -> None:
        if key in self._taken:
            raise ValueError(
                f"{self._section}.{key} is a key of the section, not an option"
            )

    def _record(self, key: str, value: Any) -> None:
        where = f"{self._section}.{key}"
        if key not in self.used:
            if self._closed:
                raise ValueError(
                    f"{where}: the block asks for this option only after the run was "
                    "built, so it is not stored with the run; read it when the block "
                    "is made"
                )
            self.used[key] = value
        elif self.used[key] != value:
            raise ValueError(
                f"{where}: the block asks for this option with two defaults, "
                f"{self.used[key]!r} and {value!r}"
            )

    def __getitem__(self, key: str) -> Any:
        """Return a given option and record it; it is an error if it is missing."""
        if key not in self:
            self._refuse_taken(key)
            raise MissingOptionError(f"{self._section}.{key}: required key is missing")
        value = super().__getitem__(key)
        self._record(key, value)
        return value

    def get(self, key: str, default: Any = None) -> Any:
        """Return a given option or the default, and record it."""
        if key in self:
            return self[key]
        self._refuse_taken(key)
        try:
            value = _freeze(default, f"{self._section}.{key}")
        except SettingsError as err:
            raise SettingsError(f"{err}; this is the default of the block") from err
        self._record(key, value)
        return default

    def __reduce__(self) -> tuple[Any, ...]:
        """Copy and pickle as the given options, without the record."""
        return (_FrozenDict, (dict(self),))


def check_known(options: Mapping[str, Any], section: str, known: Sequence[str]) -> None:
    """Refuse options that a block does not know, if it is called outside a run.

    Parameters
    ----------
    options : Mapping
        The options the block got.
    section : str
        The section of the settings, for the error message.
    known : sequence of str
        The options the block knows.

    Raises
    ------
    SettingsError
        If ``options`` is a plain mapping with an unknown option.

    Notes
    -----
    In a run the options are :class:`RecordedOptions` and nothing is checked here:
    :func:`crunja.build` reports those the block did not ask for, as an error or, for a
    block passed directly, as a warning.
    """
    if isinstance(options, RecordedOptions):
        return
    for key in options:
        if key not in known:
            _fail(
                f"{section}.{key}", f"unknown option; known options: {', '.join(known)}"
            )


# --- checks of single values ----------------------------------------------------------


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(where, f"must be a non-empty string, not {value!r}")
    return value


def _as_float(value: Any) -> float | None:
    """Return ``value`` as a finite float, or None if it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _positive(value: Any, where: str) -> float:
    result = _as_float(value)
    if result is None or result <= 0:
        _fail(where, f"must be a finite number > 0, not {value!r}")
    return result


def _integer(value: Any, where: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(where, f"must be an integer >= {minimum}, not {value!r}")
    return value


def _int_triple(value: Any, where: str, minimum: int) -> tuple[int, int, int]:
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
        or any(v < minimum for v in value)
    ):
        _fail(where, f"must be three integers >= {minimum}, not {value!r}")
    return (value[0], value[1], value[2])


def _float_triple(value: Any, where: str) -> tuple[float, float, float]:
    if not isinstance(value, tuple) or len(value) != 3:
        _fail(where, f"must be three finite numbers, not {value!r}")
    v1, v2, v3 = (_as_float(v) for v in value)
    if v1 is None or v2 is None or v3 is None:
        _fail(where, f"must be three finite numbers, not {value!r}")
    return (v1, v2, v3)


def _filter_every(value: Any) -> tuple[int, int, int]:
    """Read ``filter.every``: one interval for all directions, or one per direction."""
    values = value if isinstance(value, tuple) else (value, value, value)
    if len(values) != 3 or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values
    ):
        _fail(
            "filter.every",
            f"must be an integer >= 0 or three of them, not {value!r}",
        )
    return (values[0], values[1], values[2])


class _Table:
    """One section of the settings, read key by key.

    Unknown keys are reported first, because a misspelt key also shows up as a
    missing one.
    """

    def __init__(
        self, data: Mapping[str, Any], section: str, known: tuple[str, ...]
    ) -> None:
        self._data = _section(data, section)
        self.section = section
        for key in self._data:
            if key not in known:
                _fail(self.where(key), f"unknown key; known keys: {', '.join(known)}")

    def where(self, key: str) -> str:
        return f"{self.section}.{key}"

    def take(self, key: str, default: Any = _MISSING) -> Any:
        if self._data.get(key) is not None:
            return self._data[key]
        if default is _MISSING:
            _fail(self.where(key), "required key is missing")
        return default


# --- background state -----------------------------------------------------------------


def _material(rho0: Any, p0: Any, c0: Any, gamma: Any, prefix: str = "") -> Material:
    gamma = _positive(gamma, f"{prefix}gamma")
    rho0 = None if rho0 is None else _positive(rho0, f"{prefix}rho0")
    p0 = None if p0 is None else _positive(p0, f"{prefix}p0")
    c0 = None if c0 is None else _positive(c0, f"{prefix}c0")

    # Background state of an ideal gas: c0² = gamma · p0 / rho0. Three given
    # values must satisfy it within a relative 1e-6.
    if rho0 is not None and p0 is not None and c0 is not None:
        if not math.isclose(c0 * c0, gamma * p0 / rho0, rel_tol=1e-6):
            _fail(
                f"{prefix}c0",
                f"{c0!r} disagrees with sqrt(gamma * p0 / rho0) = "
                f"{math.sqrt(gamma * p0 / rho0)!r}; give two of rho0, p0, c0",
            )
        return Material(rho0=rho0, p0=p0, c0=c0, gamma=gamma)

    # Fill from the defaults until two values are known, rho0 first.
    if sum(v is not None for v in (rho0, p0, c0)) < 2 and rho0 is None:
        rho0 = RHO0_DEFAULT
    if sum(v is not None for v in (rho0, p0, c0)) < 2:
        p0 = P0_DEFAULT

    # Products, not powers: float ** raises OverflowError, * gives inf.
    if c0 is None:
        assert rho0 is not None and p0 is not None
        key, c0 = "c0", math.sqrt(gamma * p0 / rho0)  # c0 = sqrt(gamma p0 / rho0)
        value = c0
    elif rho0 is None:
        assert p0 is not None
        key, rho0 = "rho0", gamma * p0 / (c0 * c0)  # rho0 = gamma p0 / c0²
        value = rho0
    else:
        key, p0 = "p0", rho0 * c0 * c0 / gamma  # p0 = rho0 c0² / gamma
        value = p0
    if not math.isfinite(value) or value <= 0:
        _fail(
            f"{prefix}{key}",
            f"the computed value {value!r} is not a finite number > 0; "
            "the given values are out of range",
        )
    return Material(rho0=rho0, p0=p0, c0=c0, gamma=gamma)


def resolve_material(
    *,
    rho0: float | None = None,
    p0: float | None = None,
    c0: float | None = None,
    gamma: float = GAMMA_DEFAULT,
) -> Material:
    """Complete the background state from what is given.

    Two of ``rho0``, ``p0`` and ``c0`` determine the third through
    ``c0**2 = gamma * p0 / rho0``. Missing values are taken from the defaults
    ``rho0 = 1.204`` and ``p0 = 101325.0`` until two are known, ``rho0`` first.

    Parameters
    ----------
    rho0, p0, c0 : float, optional
        Density in kg/m³, pressure in Pa and speed of sound in m/s; all > 0.
        If all three are given, ``c0**2`` and ``gamma * p0 / rho0`` must agree
        within a relative 1e-6.
    gamma : float
        Ratio of specific heats, > 0.

    Returns
    -------
    Material
        The complete background state.

    Raises
    ------
    SettingsError
        If a value is not a finite number > 0, the three values disagree, or the
        computed value is out of the range of a float.
    """
    return _material(rho0, p0, c0, gamma)


# --- loading --------------------------------------------------------------------------


def _section(data: Mapping[str, Any], section: str) -> Mapping[str, Any]:
    value = data.get(section, _FrozenDict())
    if not isinstance(value, Mapping):
        _fail(section, f"must be a table, not {value!r}")
    return value


def _block(data: Mapping[str, Any], section: str, *, taken: str = "") -> BlockSpec:
    """Read a block section; ``taken`` names a key that is not a block option."""
    table = _section(data, section)
    if "name" not in table:
        _fail(f"{section}.name", "required key is missing")
    name = _string(table["name"], f"{section}.name")
    options = {k: v for k, v in table.items() if k not in ("name", taken)}
    return BlockSpec(name=name, options=_FrozenDict(options))


def _check_sections(data: Mapping[str, Any]) -> None:
    for section in data:
        if section not in _SECTIONS:
            _fail(section, f"unknown section; known sections: {', '.join(_SECTIONS)}")
    for section in _REQUIRED_SECTIONS:
        if section not in data:
            _fail(section, "required section is missing")


def _read(source: str | os.PathLike[str] | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    if isinstance(source, str | os.PathLike):
        with open(source, "rb") as file:
            try:
                return tomllib.load(file)
            except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
                raise SettingsError(f"{os.fspath(source)}: {error}") from error
    raise TypeError(f"expected a path or a mapping, not {type(source).__name__}")


def load_settings(source: str | os.PathLike[str] | Mapping[str, Any]) -> Settings:
    """Load and validate the settings of a run.

    Block names are not checked here but when the run is built, so that blocks
    registered after loading count.

    Parameters
    ----------
    source : str, os.PathLike or Mapping
        Path of a TOML settings file, or a mapping with the same structure. A
        mapping is copied, not changed; its values must be what TOML can hold
        (NumPy scalars and arrays are converted). Outside the block options, a
        key set to None counts as absent.

    Returns
    -------
    Settings
        The validated settings with the defaults of this module filled in.

    Raises
    ------
    SettingsError
        If a section or key is unknown, missing or has an invalid value; the
        message starts with the key, such as ``time.cfl``. If a file is not valid
        TOML, the message starts with its path.
    OSError
        If the file cannot be read.
    TypeError
        If ``source`` is neither a path nor a mapping.
    """
    data = _freeze(_read(source), "")
    _check_sections(data)

    case_folder = None
    if "case" in data:
        table = _Table(data, "case", ("folder",))
        case_folder = _string(table.take("folder"), table.where("folder"))

    equations = _block(data, "equations")
    initial_condition = _block(data, "initial_condition")

    table = _Table(data, "material", ("rho0", "p0", "c0", "gamma"))
    material = _material(
        table.take("rho0", None),
        table.take("p0", None),
        table.take("c0", None),
        table.take("gamma", GAMMA_DEFAULT),
        prefix="material.",
    )

    table = _Table(data, "geometry", ("n", "x_min", "x_max"))
    geometry = Geometry(
        n=_int_triple(table.take("n"), table.where("n"), 1),
        x_min=_float_triple(table.take("x_min"), table.where("x_min")),
        x_max=_float_triple(table.take("x_max"), table.where("x_max")),
    )
    for axis, a, b in zip(AXES, geometry.x_min, geometry.x_max, strict=True):
        if a >= b:
            _fail(
                "geometry.x_max",
                f"must be greater than x_min in {axis}: {b!r} <= {a!r}",
            )

    table = _Table(data, "discretisation", ("diff", "time", "precision"))
    diff = _string(table.take("diff"), table.where("diff"))
    time_stepper = _string(table.take("time"), table.where("time"))
    precision = _precision(table.take("precision", "single"), table.where("precision"))

    table = _Table(data, "parallelism", ("name",))
    parallelism = _string(table.take("name", "single"), table.where("name"))

    filter_: BlockSpec | None = None
    filter_every = (1, 1, 1)
    if "filter" in data:
        filter_ = _block(data, "filter", taken="every")
        every = _section(data, "filter").get("every")
        if every is not None:
            filter_every = _filter_every(every)

    table = _Table(data, "time", ("steps", "cfl", "dt"))
    steps = _integer(table.take("steps"), table.where("steps"), 1)
    cfl, dt = table.take("cfl", None), table.take("dt", None)
    if (cfl is None) == (dt is None):
        _fail("time", "give exactly one of time.cfl and time.dt")
    time = TimeSettings(
        steps=steps,
        cfl=None if cfl is None else _positive(cfl, "time.cfl"),
        dt=None if dt is None else _positive(dt, "time.dt"),
    )

    table = _Table(
        data,
        "io",
        (
            "format",
            "directory",
            "snapshot_every",
            "fields",
            "overwrite",
            "progress_every",
        ),
    )
    io_format = _string(table.take("format", "hdf5"), table.where("format"))
    directory = _string(table.take("directory", "output"), table.where("directory"))
    snapshot_every = _integer(
        table.take("snapshot_every", steps), table.where("snapshot_every"), 1
    )
    fields = table.take("fields", None)
    if fields is not None and (
        not isinstance(fields, tuple)
        or not fields
        or not all(isinstance(f, str) and f for f in fields)
        or len(set(fields)) != len(fields)
    ):
        _fail(
            table.where("fields"),
            f"must be a non-empty array of distinct names, not {fields!r}",
        )
    overwrite = table.take("overwrite", True)
    if not isinstance(overwrite, bool):
        _fail(table.where("overwrite"), f"must be true or false, not {overwrite!r}")
    progress_every = _integer(
        table.take("progress_every", 100), table.where("progress_every"), 1
    )
    io = IOSettings(
        format=io_format,
        directory=directory,
        snapshot_every=snapshot_every,
        fields=fields,
        overwrite=overwrite,
        progress_every=progress_every,
    )

    resolved: dict[str, Any] = {
        "equations": {"name": equations.name, **equations.options},
        "material": {
            "rho0": material.rho0,
            "p0": material.p0,
            "c0": material.c0,
            "gamma": material.gamma,
        },
        "geometry": {"n": geometry.n, "x_min": geometry.x_min, "x_max": geometry.x_max},
        "discretisation": {"diff": diff, "time": time_stepper, "precision": precision},
        "parallelism": {"name": parallelism},
        "time": {"steps": steps}
        | ({"cfl": time.cfl} if time.dt is None else {"dt": time.dt}),
        "initial_condition": {
            "name": initial_condition.name,
            **initial_condition.options,
        },
        "io": {
            "format": io.format,
            "directory": io.directory,
            "snapshot_every": io.snapshot_every,
        }
        | ({} if io.fields is None else {"fields": io.fields})
        | {"overwrite": io.overwrite, "progress_every": io.progress_every},
    }
    if case_folder is not None:
        resolved["case"] = {"folder": case_folder}
    if filter_ is not None:
        resolved["filter"] = {
            "name": filter_.name,
            **filter_.options,
            "every": filter_every,
        }

    return Settings(
        equations=equations,
        material=material,
        geometry=geometry,
        diff=diff,
        time_stepper=time_stepper,
        precision=precision,
        parallelism=parallelism,
        filter=filter_,
        filter_every=filter_every,
        time=time,
        initial_condition=initial_condition,
        io=io,
        case_folder=case_folder,
        resolved=_freeze(resolved, ""),
    )


# --- precision ------------------------------------------------------------------------


def _precision(value: Any, where: str) -> str:
    if not isinstance(value, str) or value not in PRECISIONS:
        _fail(where, f"must be one of {', '.join(PRECISIONS)}, not {value!r}")
    return value


def apply_precision(precision: str) -> np.dtype[Any]:
    """Return the floating-point type of a precision and prepare JAX for it.

    ``"double"`` turns on JAX's 64-bit switch (``jax_enable_x64``) if it is off.
    Call it before any JAX array is made, because arrays made before keep their
    type. ``"single"`` never changes the switch, so single and double precision
    runs can share one interpreter once the switch is on; with the switch on,
    JAX makes float64 arrays from Python floats, so pass the returned type
    explicitly when making arrays.

    Parameters
    ----------
    precision : {"single", "double"}
        The precision of the run.

    Returns
    -------
    numpy.dtype
        ``float32`` or ``float64``.

    Raises
    ------
    SettingsError
        If ``precision`` is not ``"single"`` or ``"double"``.
    """
    precision = _precision(precision, "precision")
    if precision == "double" and not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)
    return PRECISIONS[precision]
