"""Registry of building blocks.

Every building block is registered under a kind and a name: most blocks are
plain functions, a few are other objects, such as a set of equations. A settings
file selects blocks by name, and users add their own blocks with :func:`register`
without changing crunja.

What a block of each kind is. Those of ``parallelism``, ``diff`` and ``filter`` are
functions that make an operator for a grid:

- ``parallelism``: ``(grid)`` -> ``fill_edge(f, axis, width)``,
  :data:`crunja.parallelism.FillEdge`
- ``diff``: ``(grid, fill_edge)`` -> ``diff(f, axis)``, :data:`crunja.diff.Diff`
- ``filter``: ``(options, grid, fill_edge)`` -> ``filter(f, axis)``,
  :data:`crunja.filter.Filter`
- ``time``: the time stepper itself, ``(rhs, state, params, t, dt)`` -> the state at
  ``t + dt``, :data:`crunja.time.Stepper`
- ``initial_condition``: ``(grid, equations, params, options)`` -> the state at the
  start, :data:`crunja.initial_condition.InitialCondition`
- ``equations``: an :class:`crunja.equations.EquationSet`
- ``io``: an :class:`crunja.io.OutputFormat`
"""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

KINDS: tuple[str, ...] = (
    "equations",
    "diff",
    "filter",
    "time",
    "initial_condition",
    "parallelism",
    "io",
)

# kind -> name -> block
_REGISTRY: dict[str, dict[str, Any]] = {kind: {} for kind in KINDS}


class UnknownBlockError(KeyError):
    """Raised when no block of the requested kind has the requested name."""

    def __str__(self) -> str:
        """Return the message without the quotes that KeyError adds."""
        return str(self.args[0]) if len(self.args) == 1 else super().__str__()


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; valid kinds: {', '.join(KINDS)}")


def register(kind: str, name: str, *, overwrite: bool = False) -> Callable[[T], T]:
    """Register a building block under a kind and a name.

    Parameters
    ----------
    kind : str
        Kind of the block, one of :data:`KINDS`.
    name : str
        Name by which a settings file selects the block.
    overwrite : bool, optional
        Replace a block already registered under this kind and name. Default is
        False, which raises an error instead.

    Returns
    -------
    Callable
        Decorator that registers the block and returns it unchanged.

    Raises
    ------
    ValueError
        If `kind` is not one of :data:`KINDS`, if `name` is not a non-empty
        string, or if a block of this kind is already registered under `name`
        and `overwrite` is False.

    Notes
    -----
    Running the same registration twice, for example by running a notebook cell
    again or by reloading a module, raises the error for an existing name. Pass
    ``overwrite=True`` in code that is meant to be run again.

    Examples
    --------
    >>> @register("initial_condition", "my_pulse")  # doctest: +SKIP
    ... def my_pulse(grid, equations, params, options): ...
    """
    _check_kind(kind)
    if not isinstance(name, str) or not name:
        raise ValueError(f"a block name must be a non-empty string, not {name!r}")

    def decorator(block: T) -> T:
        if name in _REGISTRY[kind] and not overwrite:
            raise ValueError(
                f"a {kind} block named {name!r} is already registered; "
                "pass overwrite=True to replace it"
            )
        _REGISTRY[kind][name] = block
        return block

    return decorator


@contextlib.contextmanager
def unchanged_on_error() -> Iterator[None]:
    """Undo all registrations made in a ``with`` block if it ends with an error."""
    before = {kind: dict(blocks) for kind, blocks in _REGISTRY.items()}
    try:
        yield
    except BaseException:
        _REGISTRY.update(before)
        raise


def get(kind: str, name: str) -> Any:
    """Return the building block registered under a kind and a name.

    Parameters
    ----------
    kind : str
        Kind of the block, one of :data:`KINDS`.
    name : str
        Name of the block.

    Returns
    -------
    Any
        The registered block.

    Raises
    ------
    ValueError
        If `kind` is not one of :data:`KINDS`.
    UnknownBlockError
        If no block of this kind is registered under `name`, also when `name` is
        not a string; the message lists the available names.
    """
    _check_kind(kind)
    if not isinstance(name, str) or name not in _REGISTRY[kind]:
        names = ", ".join(available(kind)) or "none"
        raise UnknownBlockError(f"no {kind} block named {name!r}; available: {names}")
    return _REGISTRY[kind][name]


def available(kind: str) -> tuple[str, ...]:
    """Return the names registered for a kind, sorted.

    Parameters
    ----------
    kind : str
        Kind of the blocks, one of :data:`KINDS`.

    Returns
    -------
    tuple of str
        Sorted names of the registered blocks of this kind.

    Raises
    ------
    ValueError
        If `kind` is not one of :data:`KINDS`.
    """
    _check_kind(kind)
    return tuple(sorted(_REGISTRY[kind]))
