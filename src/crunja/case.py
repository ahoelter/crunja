"""The case folder of a run: Python files with the blocks of a research case.

The settings name the folder by an absolute path, ``~`` for the home folder allowed::

    [case]
    directory = "~/my_cases/gauss_test"

:func:`crunja.build` runs every Python file of this folder before it looks up the
blocks, so a block registered there with :func:`crunja.register` can be named in the
settings. CRUNA does the same at compile time: ``cruna.conf`` names ``USER`` and
``CASE``, and all sources of ``usr/<USER>/<CASE>`` are compiled with the core. There a
file replaces the core file of the same name; here the name of a block counts, not that
of its file.

Rules for a case folder:

- Only the ``.py`` files directly in the folder are run, in alphabetical order, not
  those in subfolders. An ``__init__.py`` is run like any other file.
- Each file is run once per Python process. After a change, start a new one. An array
  made when the file is run keeps the precision of the first run; make arrays in the
  blocks, with the type of the grid.
- The files import each other with relative imports, ``from .helpers import width``.
- What a script does, such as a plot or a run of the case, belongs under
  ``if __name__ == "__main__":``; otherwise every run of the case does it as well. A
  script that starts such a run must not register or import the blocks itself, because
  the run registers them.
- A block of the case should have a new name. ``crunja.register(..., overwrite=True)``
  can replace a built-in one, but the output then shows only the built-in name.

Running a settings file runs the code of its case folder: read both first if they come
from someone else.
"""

import hashlib
import importlib
import os
import sys
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path

from crunja.settings import SettingsError

__all__ = ["load_case"]


def _python_files(folder: str) -> tuple[Path, list[Path]]:
    """Return the case folder and its Python files in alphabetical order."""
    path = Path(os.path.expanduser(folder))
    if not path.is_absolute():
        raise SettingsError(
            f"case.directory: must be an absolute path or start with ~, not {folder!r}"
        )
    if not path.is_dir():
        raise SettingsError(f"case.directory: {folder!r} is not a folder")
    path = path.resolve()
    # Names that start with a dot belong to hidden files, such as those of editors.
    files = sorted(file for file in path.glob("[!.]*.py") if file.is_file())
    if not files:
        raise SettingsError(f"case.directory: {folder!r} has no Python files")
    for file in files:
        if "." in file.stem:
            raise SettingsError(
                f"case.directory: {file.name!r} cannot be loaded; use a name without a "
                "dot before .py"
            )
    return path, files


def load_case(folder: str) -> None:
    """Run the Python files of a case folder, which registers the blocks of the case.

    Parameters
    ----------
    folder : str
        The absolute path of the folder; ``~`` stands for the home folder.

    Raises
    ------
    SettingsError
        If the path is relative or not that of a folder, or the folder has no Python
        file or one whose name has a dot before ``.py``.
    RuntimeError
        If a file ends Python, for example with ``sys.exit()``.

    Notes
    -----
    Other errors in a file are raised as they are, with a note for notebooks: the blocks
    registered before the error stay registered, so after correcting the file the kernel
    must be restarted.

    The files become the modules of a package of their own, so a file called ``io.py``
    does not hide a module of Python.
    """
    path, files = _python_files(folder)
    # One package per folder. Python keeps its modules, so each file is run only once.
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
    package = f"crunja_case_{digest}"
    if package not in sys.modules:
        spec = ModuleSpec(package, None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        sys.modules[package] = module_from_spec(spec)
    importlib.invalidate_caches()  # finds files that were written a moment ago
    for file in files:
        try:
            importlib.import_module(f"{package}.{file.stem}")
        except SystemExit as err:
            raise RuntimeError(
                f"the case file {str(file)!r} ended Python while it was loaded; "
                'put the code of a script under if __name__ == "__main__":'
            ) from err
        except Exception as err:
            err.add_note(
                "In a notebook: correct the case file, then restart the kernel."
            )
            raise
