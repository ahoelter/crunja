<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/crunja_logo_white.png">
    <img alt="Logo of crunja: a running ninja who sends out sound waves" src="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/crunja_logo_black.png" width="320">
  </picture>
</p>

# crunja

crunja is a finite-difference time-domain framework for acoustics and fluid dynamics,
written in Python with [JAX](https://docs.jax.dev). The same code runs on CPUs and GPUs,
and JAX can differentiate a whole simulation, which is the basis for gradient-based
optimization.

The name stands for **C**ompressible **R**eactive **U**nsteady **N**avier-Stokes
**J**ust-In-Time **A**utomatic-Differentiation. The Navier-Stokes equations are
planned for a later version.

> **Early stage:** the interface may still change. So far crunja computes linear
> acoustics in a box that is periodic in every direction. The
> [roadmap](https://github.com/ahoelter/crunja/issues/26) lists what follows.

The documentation is at [crunja.readthedocs.io](https://crunja.readthedocs.io).

## Installation

crunja needs Python 3.12 or newer. Until the first release on PyPI, install it from this
repository, best in a virtual environment:

```bash
pip install "crunja[plot] @ git+https://github.com/ahoelter/crunja"
```

This installs JAX for CPUs. The documentation shows the
[installation for GPUs](https://crunja.readthedocs.io/en/latest/getting_started.html#installation).

## Example

A Gaussian pressure pulse in a periodic box of 1 m, described by a
[settings file](https://github.com/ahoelter/crunja/blob/main/usr/example/gauss_pulse_periodic/settings.toml):

```bash
mkdir pulse
cd pulse
curl -O https://raw.githubusercontent.com/ahoelter/crunja/main/usr/example/gauss_pulse_periodic/settings.toml
crunja run
crunja plot_slice output
```

`crunja run` takes the `settings.toml` of the current folder and writes the results to
`output/snapshots.h5`. `crunja plot_slice` saves a picture of the last snapshot,
`pressure_5.png`.
[Getting started](https://crunja.readthedocs.io/en/latest/getting_started.html) explains
the settings and shows the same run from Python.

On a CPU, JAX uses several cores by itself; a small grid may run on one. The settings
file has no entry for this: `NPROC=4 crunja run` limits the computation to four threads.

## Working from a clone

To read or change the code, clone the repository and install it with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ahoelter/crunja
cd crunja
uv sync --extra plot
```

One link, made in the folder of the clone, makes the command available in every folder,
if `~/.local/bin` is on the `PATH`:

```bash
ln -s "$PWD/.venv/bin/crunja" ~/.local/bin/crunja
```

Use a link, not a copy: Python looks for modules first in the folder of the command, so
a `.py` file next to a copy could replace a module of Python or of crunja. Without the
link, activate the environment with `source .venv/bin/activate`. In both cases a run
uses the branch that is checked out in the clone.

## Relation to CRUNA

crunja is a new version, written in Python, of the Fortran toolkit
[CRUNA](https://github.com/cruna-toolkit/public). The numerical methods implemented so
far are also in CRUNA; the page
[References](https://crunja.readthedocs.io/en/latest/references.html) lists them with
their sources and the matching files of CRUNA.

An automated test (`tests/test_cruna_comparison.py`) compares a run with a CRUNA solution
of the same case, a Gaussian pulse in a periodic box: pressure and velocity agree to
rounding error, in single and in double precision.

## License

crunja is distributed under the
[BSD 3-Clause License](https://github.com/ahoelter/crunja/blob/main/LICENSE).
