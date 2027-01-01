# Working on crunja

The rules for changing crunja, the same for people and for coding agents. What ruff,
mypy and the tests check by themselves is not repeated here.

crunja is a finite-difference time-domain framework for acoustics and fluid dynamics,
written in Python with JAX, and a new version of the Fortran toolkit CRUNA. The
[documentation](https://crunja.readthedocs.io) explains the settings, the course of a
run and the building blocks.

## Setup and checks

crunja is developed with [uv](https://docs.astral.sh/uv/). `uv sync` installs it with
the development tools. All of these must pass, and GitHub runs them for every pull
request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
JAX_ENABLE_X64=0 uv run pytest
JAX_ENABLE_X64=1 uv run pytest -m ""
uv run --extra docs sphinx-build -W -b html docs docs/_build/html
```

GitHub also runs the tests on a newer Python and builds the package.

The tests run with JAX's 64-bit switch off and on, because the switch changes the number
types. No test may turn it on in the test process; one that needs this runs in a
subprocess. `-m ""` adds the tests marked `slow`. Each of the two runs takes several
minutes; while you work, run single files, such as `uv run pytest tests/test_diff.py`.

## Code

- **Building blocks:** equations, derivatives, filters, time steppers, initial
  conditions, edge layers and output formats are registered by kind and name;
  `src/crunja/registry.py` says what a block of each kind is. A new method is a new
  block, not a special case in an existing one. Its module is imported in the
  `__init__.py` of its kind and listed in `docs/api.md`.
- **Pure functions:** the blocks that compute have no side effects, so that JAX can
  compile and differentiate them. Apart from the registry, no module keeps a state that
  changes a result.
- **Number types:** no floating-point type is fixed in a computation; arrays take
  `grid.dtype`.
- **Arrays:** the shape of a field is `(n1, n2, n3)`, for the directions `x1`, `x2` and
  `x3`, never x, y and z. A direction with one grid point is not computed
  (`grid.active`), which gives 2D and 1D runs. The fields are named `pressure`,
  `velocity_1`, `velocity_2`, `velocity_3`. All values are in SI units.
- **Output files:** a new version reads the output files of all versions on PyPI.
- **Only what is needed:** every function, option and special case serves a run or a
  user of crunja; none is there only for a test.
- **Order in a file of `src/`:** constants and types, then errors and data classes, then
  functions. Everything stands below what it uses, so a class that calls a helper stands
  among the functions. Files longer than about 250 lines have section lines
  (`# --- name ---`).
- **Docstrings and comments:** the API reference is made from the docstrings, so they
  are in NumPy style and name units, defaults and errors. A short comment stands at
  every computation one would show in a paper.
- **Names:** abbreviations in class names are written in capitals (`RHS`, `IOSettings`).
  Modules and constants are named by their content, not by the paper it comes from.
- **Spelling:** American in names and texts, such as "optimization", "center" and "color".
- **Sources:** the docstring of a module names the publication of its method and the
  equation or table used, unless it is a textbook method. Look the number up in the
  publication; never cite it from memory. The method is also listed in
  `docs/references.md`, and the publication in `docs/references.bib`.

## Contributions

1. Open an issue first, or comment on an existing one. New runtime dependencies and
   changes to the workflows in `.github/` need the maintainer's agreement there.
2. Make one branch and one small pull request per issue, with `Closes #n` in its text.
3. Write the test first and see it fail. A test of the terminal output looks for a line
   by its content, never by its position, so that lines can be added later.
4. Leave the existing tests as they are: new code passes the tests on `main` without
   editing, weakening, skipping or deleting one. New tests are welcome. If an existing
   test looks wrong, say so in the issue or the pull request; it is changed only with
   the maintainer's agreement.
5. Add a line to `CHANGELOG.md` if users can see the change, and describe new settings
   in `docs/getting_started.md`.
6. Write the commit message as one imperative sentence, such as "Add documentation
   skeleton".

## Contributions made with AI

AI tools are welcome, under two conditions:

- The pull request says which tool was used, and for what.
- The person who opens the pull request has read every line of the code, has checked the
  tests for plausibility, and is responsible for both.
