<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/crunja_logo_white.png">
    <img alt="Logo of crunja: a running ninja who sends out sound waves" src="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/crunja_logo_black.png" width="320">
  </picture>
</p>

# crunja

[![PyPI](https://img.shields.io/pypi/v/crunja)](https://pypi.org/project/crunja/)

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

crunja needs Python 3.12 or newer. Install it from PyPI, best in a virtual environment:

```bash
pip install "crunja[plot]"
```

This installs JAX for CPUs. The documentation shows the
[installation for GPUs](https://crunja.readthedocs.io/en/latest/getting_started.html#installation).

## Example

A Gaussian pressure pulse in a periodic box of 1 m, described by a
[settings file](https://github.com/ahoelter/crunja/blob/v0.1.0/usr/example/gauss_pulse_periodic/settings.toml):

```bash
mkdir pulse
cd pulse
curl -O https://raw.githubusercontent.com/ahoelter/crunja/v0.1.0/usr/example/gauss_pulse_periodic/settings.toml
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

Parts of crunja are derived from CRUNA (Copyright (c) 2024, cruna-toolkit, BSD 3-Clause
License).

## Performance

How many grid points one device advances by one time step per second, for a Gaussian
pulse in a periodic cube. More is better.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/throughput_dark.svg">
    <img alt="Grid-point updates per second over the number of grid points, for crunja on two GPUs and for crunja and CRUNA on 192 CPU cores and on one core" src="https://raw.githubusercontent.com/ahoelter/crunja/main/docs/_static/throughput_light.svg" width="830">
  </picture>
</p>

| Hardware | Code | Highest, single | Highest, double | Largest grid, single | Largest grid, double |
|---|---|---|---|---|---|
| NVIDIA H200 | crunja | 4.71 billion/s (256³) | 2.83 billion/s (192³) | 1024³ | 832³ |
| NVIDIA A100 80 GB | crunja | 2.43 billion/s (256³) | 1.28 billion/s (192³) | 832³ | 704³ |
| 2 × AMD EPYC 9654, all 192 cores | crunja | 151 million/s (1152³) | 79.2 million/s (1152³) | 1152³ (tested) | 1152³ (tested) |
| 2 × AMD EPYC 9654, all 192 cores | CRUNA | 306 million/s (96³) | 155 million/s (96³) | 1152³ (tested) | 1152³ (tested) |
| AMD EPYC 9654, one core | crunja | 25.0 million/s (96³) | 11.1 million/s (96³) | 576³ (tested) | 576³ (tested) |
| AMD EPYC 9654, one core | CRUNA | 3.25 million/s (96³) | 2.61 million/s (96³) | 576³ (tested) | 576³ (tested) |

Behind each value stands the grid it was measured on. The largest grid is the largest one
that fitted into the memory of the GPU, of which JAX was allowed to use 95 %. On the CPU
it is only the largest one tested.

- **Case:** linear acoustics, explicit central differences and filter of order 6,
  fourth-order Runge-Kutta method, filter after every step. Compiling and writing output
  are not included. The best of three runs counts.
- **GPU or CPU:** crunja is at its best on a GPU: on the same grid, one GPU is 18 to 76
  times as fast as all 192 CPU cores. It uses many cores only partly: on 192 cores it is
  2 to 9 times as fast as on one core, and the three runs differ by 6 to 45 %. A CPU is
  enough for small cases, and for developing and testing a case before it runs on a GPU.
- **Compared with CRUNA:** on 192 cores CRUNA is faster on small grids, 6 times at 96³
  and 1.5 times at 384³. At 576³ and 768³ they differ by less than a factor of 1.3, and at
  1152³ crunja is 1.2 times (single precision) and 1.4 times (double precision) as fast.
  On one core crunja is 4 to 8 times as fast.
- **Different design:** CRUNA is designed for implicit schemes, which crunja does not
  provide yet. For every derivative and filter it rearranges the data into complete grid
  lines, and its filter solves an equation system also in the explicit case measured here.
  With its implicit sixth-order derivative, which is more accurate on the same grid, a
  step of CRUNA takes 5 to 41 % longer on 192 cores and 55 to 82 % longer on one core.

Measured on 2026-12-30 with crunja at commit `8ee9732` and JAX 0.12.1. The
[result files](https://github.com/ahoelter/crunja/tree/main/benchmarks/results) hold every
run and describe how they were made.

## Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25867006.svg)](https://doi.org/10.5281/zenodo.25867006)

This DOI stands for all versions of crunja. If you publish results, please cite the
version you used: Zenodo lists the DOI of each one.

## License

crunja is distributed under the
[BSD 3-Clause License](https://github.com/ahoelter/crunja/blob/main/LICENSE).
