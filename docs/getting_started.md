# Getting started

## Installation

crunja needs Python 3.12 or newer and is tested on Linux only. Install it from PyPI, best
in a virtual environment:

```bash
pip install "crunja[plot]"
```

`plot` adds matplotlib, which only the plots need. This installs JAX for CPUs. For an
NVIDIA GPU, add the extra that fits the CUDA version of the driver, `cuda12` or `cuda13`:

```bash
pip install "crunja[plot,cuda12]"
```

JAX then uses the GPU by itself; the start of a run shows the device.

## The first run

A run is described by a settings file. Save this one, a Gaussian pressure pulse in a
periodic box, as `settings.toml` in an empty folder:

```{literalinclude} ../usr/example/gauss_pulse_periodic/settings.toml
:language: toml
:start-at: "[equations]"
```

Start it in this folder:

```bash
crunja run settings.toml
```

The terminal shows what is computed, the CFL number and the progress. The results are in
the folder `output`, in the file `snapshots.h5`. Save a picture of the last snapshot,
here `pressure_5.png`, with

```bash
crunja plot_slice output
```

`crunja plot_slice --help` lists the options, such as another snapshot or another plane.

The same from Python:

```python
import logging

import crunja

# Show the progress of the run, as the command does.
logging.basicConfig(format="%(message)s")
logging.getLogger("crunja").setLevel(logging.INFO)

folder = crunja.run("settings.toml")
data = crunja.read(folder)
data.time  # time of each snapshot in s
data.fields["pressure"]  # shape (snapshots, n1, n2, n3), in Pa

ax = crunja.plot.plot_slice(folder)
ax.figure.savefig("pressure.png")
```

## What happens in a run

```{image} _static/crunja_run_light.svg
:class: only-light mb-3
:alt: Flowchart of a run, from the settings file to the plot
:width: 100%
```

```{image} _static/crunja_run_dark.svg
:class: only-dark mb-3
:alt: Flowchart of a run, from the settings file to the plot
:width: 100%
```

*One run of crunja.* Blue: what crunja does; gray: building blocks, each at the step it
implements; boxes without color: files and folders.

1. crunja reads the settings, looks up the building blocks they name, and makes the
   grid, the parameters of the equations, the initial state $q^0$ and the time step
   $\Delta t$. A time step more than 5 % above the stability limit is refused,
   and one above 90 % of it gives a warning.
2. JAX compiles a loop over $N$ time steps. In each step the time stepper calls the
   right-hand side of the equations, which takes the spatial derivatives, and the filter
   then acts along each direction.
3. After $N$ steps the run returns from the compiled loop. It stops if a field has a value
   that is NaN or infinite, reports the progress, and writes a snapshot if one is due.
   $N$ is `progress_every` of the section `[io]`, or fewer steps up to the next snapshot.

## The settings file

The file is written in [TOML](https://toml.io). An unknown section or key is an error,
so a misspelled one is never ignored. Units are SI units. The directions are `x1`, `x2` and
`x3`; a direction with one grid point is not computed, which gives 2D and 1D runs.

### `[equations]`

| Key | Meaning | Default |
|---|---|---|
| `name` | the equations: `linear_acoustic_p_u` | required |

### `[material]`

The background state. Two of `rho0`, `p0` and `c0` determine the third through
`c0² = gamma p0 / rho0`; without any entry it is air at 20 °C.

| Key | Meaning | Default |
|---|---|---|
| `rho0` | density in kg/m³ | 1.204, or from `p0` and `c0` |
| `p0` | pressure in Pa | 101325, or from `rho0` and `c0` |
| `c0` | speed of sound in m/s | from `rho0` and `p0` |
| `gamma` | ratio of specific heats | 1.4 |

### `[geometry]`

| Key | Meaning | Default |
|---|---|---|
| `n` | number of grid points per direction | required |
| `x_min`, `x_max` | corners of the box in m | required |

The spacing is `(x_max - x_min) / n`: in a periodic box, `x_max` is the same point as
`x_min` and is not counted twice.

### `[discretization]`

| Key | Meaning | Default |
|---|---|---|
| `diff` | derivative: `explicit_central_o2`, `explicit_central_o4` or `explicit_central_o6` | required |
| `time` | time stepper: `rk4` | required |
| `precision` | `"single"` or `"double"` | `"single"` |

### `[parallelism]`

| Key | Meaning | Default |
|---|---|---|
| `name` | how points at the edge of the grid get their neighbors: `single`, on one device | `"single"` |

### `[filter]`

Leave the section out for a run without a filter.

| Key | Meaning | Default |
|---|---|---|
| `name` | `explicit_central_o2`, or the same with `o4`, `o6`, `o8` or `o10` | required |
| `alpha` | parameter of the filter; only 0, the explicit filter, is available so far | 0 |
| `every` | steps between two applications, one number or one per direction; 0 turns the filter off | 1 |

### `[time]`

Give either `dt` or `cfl`, not both.

| Key | Meaning | Default |
|---|---|---|
| `steps` | number of time steps | required |
| `dt` | time step in s | `dt` or `cfl` is required |
| `cfl` | CFL number, from which the time step follows | `dt` or `cfl` is required |

### `[initial_condition]`

| Key | Meaning | Default |
|---|---|---|
| `name` | the initial state: `gauss_pulse` | required |
| `center` | center of the pulse in m | the middle of the box |
| `amplitude` | in Pa | 10 |
| `gauss_width` | width of the pulse in grid spacings | 10 |

### `[io]`

The initial state and the state after the last step are always stored.

| Key | Meaning | Default |
|---|---|---|
| `directory` | folder of the results; a relative path starts in the folder where the run is started | `"output"` |
| `snapshot_every` | steps between two snapshots | `steps` |
| `fields` | names of the fields to store, such as `["pressure"]` | all fields |
| `overwrite` | whether the results of an earlier run may be replaced | `true` |
| `progress_every` | steps between two progress messages and checks for NaN | 100 |
| `format` | output format: `hdf5` | `"hdf5"` |

### `[case]`

Only for a run with building blocks of your own, see below.

| Key | Meaning | Default |
|---|---|---|
| `directory` | absolute path of the folder with their Python files; `~` is the home folder | required |

The results hold the complete settings with all defaults, so a run can be repeated from
them:

```python
crunja.run(crunja.read("output").settings)
```

## Your own building blocks

The equations, the derivative, the filter, the time stepper, the initial condition, the
edge layer and the output format are building blocks, which the settings select by name.
{py:func}`crunja.register` adds one of your own, without a change of crunja. Most blocks
are plain functions; {py:mod}`crunja.registry` describes what a block of each kind takes
and returns. This may still change before version 1.0.

This initial condition puts two pulses into the box:

```{literalinclude} ../usr/example/two_pulses_periodic/pulse.py
:language: python
```

Save it in a folder of its own and name the folder and the block in the settings:

```toml
[case]
directory = "~/my_cases/two_pulses"

[initial_condition]
name = "two_pulses"
amplitude = 5.0
```

crunja runs every Python file of this folder before the run, see {py:mod}`crunja.case`.
The complete example is in
[`usr/example`](https://github.com/ahoelter/crunja/tree/main/usr/example) of the
repository.
