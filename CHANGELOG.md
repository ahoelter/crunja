# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Python package `crunja` with its build configuration and development tooling.
- Registry of building blocks: `crunja.register` adds a block under a kind and a name;
  an unknown name gives an error that lists the available ones.
- Settings: `crunja.load_settings` reads a TOML file or a mapping, fills in the
  defaults and names the key of every invalid entry; the background state is
  completed from any two of density, pressure and speed of sound.
- Grid and state: `crunja.geometry.make_grid` makes the uniform grid of a periodic box
  (spacing `(x_max - x_min) / n`, end point excluded), and `crunja.state.zeros_state` the
  fields of a set of equations; every array has the configured floating-point type.
- Edge layer: the `parallelism` block `single` fills the edge layer that stencils
  read their neighbors from, periodically on one device;
  `crunja.parallelism.check_width` refuses a grid with too few points for a stencil
  and names the axis. An axis with a single grid point is inactive (`Grid.active`)
  and needs no layer, which allows 2D and 1D runs.
- Derivatives: the `diff` blocks `explicit_central_o2`, `explicit_central_o4` and
  `explicit_central_o6` are explicit central differences of order 2, 4 and 6 (Lele,
  1992; Hölter et al., 2024, Appendix), as in CRUNA; the derivative along an axis with
  a single grid point is zero.
- Filters: the `filter` blocks `explicit_central_o2` to `explicit_central_o10` are the
  explicit Padé-type filters of order 2 to 10 (Gaitonde and Visbal, 2000, Table 1), i.e.
  at `alpha = 0`, as in CRUNA; `alpha` may be left out or set to 0. Implicit filters
  will be separate blocks. Nothing is filtered along an axis with a single grid point.
- Equations: the `equations` block `linear_acoustic_p_u`, the linear acoustic equations
  for pressure and velocity (Hölter et al., 2024, eq. 2), as in CRUNA; density and speed
  of sound are parameters of the right-hand side, so gradients can be taken with respect
  to them. Each set of equations states its largest signal speed, for the CFL number.
- Time stepping: the `time` block `rk4`, the classical fourth-order Runge-Kutta scheme,
  as in CRUNA; it states its stability limit on the imaginary axis, `2√2`, for the CFL
  check before a run.
- Initial condition: the `initial_condition` block `gauss_pulse`, a Gaussian pressure
  pulse with zero velocity (Sakamoto, 2007, eq. 27); its width is given in grid spacings,
  its distance is the shortest periodic one, and in 2D and 1D runs it uses the active
  axes only.
- Assembly: `crunja.build(settings)` makes a run from its settings (grid, building
  blocks, initial state, time step and step function) and `crunja.advance` runs a
  number of steps as one compiled loop that can be differentiated. A step is the time stepper
  followed by the filter per direction at its interval, as in CRUNA. Blocks can also be
  passed to `build` directly. `import crunja` registers the built-in blocks.
- CFL check: before a run the CFL number is logged and compared with the stability
  limit of the scheme, from the largest signal speed, the stencil's largest modified
  wavenumber and the time stepper's limit on the imaginary axis; a time step more than
  5 % above the limit is refused, one above 90 % of it gives a warning.
- Output: the `io` block `hdf5` writes the snapshots of a run to one self-describing
  file `snapshots.h5` in the run folder (fields under their names with unit and position,
  grid coordinates, time and step of each snapshot, the resolved settings, the crunja
  version, the time step and the CFL number); `settings.io.fields` selects the fields
  written. The file is complete after every snapshot and is used without HDF5 file
  locking, so a program that holds it open for reading cannot stop a run.
  If the disk has no room for the next snapshot, the run stops with a message and the
  file stays readable.
  Snapshots above 1 GiB are stored in several chunks, so that HDF5 1.x can write and
  read them too.
  `crunja.read` reads the output of a run folder back, only the requested fields and
  snapshots.
- Run: `crunja.run` runs a case from a settings file, a mapping or loaded settings and
  writes the initial state, the state after every `snapshot_every` steps and the last
  one to the run folder, `io.directory`, where a `~` at the start is the home folder.
  The output of an earlier run is replaced, or kept with an error if
  `overwrite = false`; it is replaced only once the time loop is compiled and the new
  file holds the initial state, so an error before the first step never costs an earlier
  result. If a second run replaces the output of a run that is still going, the first
  run stops with an error and leaves the new output as it is. The run stops when a field
  has a value that is NaN or infinite, and keeps the snapshots up to then. This check
  and the progress messages come every `progress_every` steps (100 if it is not set),
  independent of the snapshots.
- Complete settings: the settings stored with a run hold every option its blocks used,
  also the defaults, so the run can be repeated from its output even if a default
  changes later. A block passed directly appears under its Python name and has to be
  passed again. An option that the block named in the settings does not ask for is an
  error, also for the equations and for blocks of users; next to a block passed directly
  it gives a warning. An option that a block reads with `options[key]` and that is
  missing gives an error that names the section and the option.
- Command: `crunja run settings.toml`, or `python -m crunja run settings.toml`, starts a
  run from the terminal and shows a banner, the device, the CFL number, the progress and
  the output folder. Without a file name it takes `settings.toml` in the current folder.
  Wrong settings give one error line and exit code 2, a run that stops gives one error
  line and exit code 1.
- Case folder: `case.directory` in the settings names a folder by its absolute path. Its
  Python files are run before a run is built, so a settings file can name the blocks
  registered there, also with `crunja run`. A script in this folder needs the line
  `if __name__ == "__main__":`, otherwise every run executes it.
- Plot: `crunja.plot.plot_slice(run_dir)` shows a plane through a stored field, chosen
  by its position in m, with the time, the snapshot and the plane in the title; it also
  works during a run. `crunja.plot.use_latex()` draws the text with LaTeX, which then
  has to be installed. matplotlib is needed only for the plots:
  `pip install "crunja[plot]"`.
- Command: `crunja plot_slice RESULTS` saves a plane through a stored field as a
  picture, with the options of `plot_slice`, `--latex` and `-o` for the file, whose
  ending sets the type (`.png` if it has none); by default `<field>_<snapshot>.png` in
  the current folder. `RESULTS` is any folder that
  holds the output, also one moved away from the run folder. It never opens a window,
  so it also works on a cluster.
- Field symbols: a field has an optional symbol for labels (`p'`, `u_1`, `u_2`, `u_3`),
  stored in the output; `crunja.read` returns the description of each field read. Units
  are LaTeX math notation, such as `kg/m^3`, and may not contain `$`.
- Examples: `usr/example/gauss_pulse_periodic` runs a Gaussian pulse with built-in
  blocks and plots it with `run.py`; `usr/example/two_pulses_periodic` adds an initial
  condition of its own through its case folder. Own cases go next to them, as
  `usr/<name>/<case>`; git ignores every folder in `usr/` except `usr/example/`.
- Timing: `benchmarks/gauss_pulse_timing.py` times the time loop on the available
  device, without the time to compile; it repeats the timed run and can append the result
  to a file, with the versions, the commit and the date.
- Throughput: the README shows how many grid points crunja advances per second on two
  GPUs and on a CPU node, next to CRUNA on the same kind of node, and how large a grid
  fits. The measured values are in `benchmarks/results/`;
  `benchmarks/throughput_figure.py` makes the figure and the table from them.
- Summary of a run: before the first step `crunja.run` logs what it computes, one line
  per section of the settings stored with the run, with every block and every option it
  used; `crunja.describe` returns it as text, and `crunja run` adds the date, the host
  and the settings file.
- Times of a run: the loops are compiled before the first step and the time to compile
  is shown; the time stepper alone, without the filter, is timed once before the first
  step; each progress line shows the wall time per step and the time left
  (`step 10 of 50, t = 0.0002 s, 0.21 s / step, 8 s left`), the last line the time of
  all steps.
- Faster steps on a CPU with a filter that acts in every step: the time stepper and the
  filter are kept apart in the compiled step (1.8 to 2.7 times faster for the Gaussian
  pulse on 100 and 128 points per direction); on a GPU the time is unchanged.
- Verification: the Gaussian pulse agrees with its exact solution (Sakamoto, 2007) in 3D
  and 2D; the largest error on 96 points per direction is below 5e-6 of the amplitude.
- Comparison with CRUNA: a test runs a Gaussian pulse in a periodic box and compares
  pressure and velocity with a CRUNA solution of the same case; they agree to rounding
  error, in single and in double precision.
- Documentation at <https://crunja.readthedocs.io>: getting started with the settings
  file explained, the API reference from the docstrings, the sources of the implemented
  methods, and two flowcharts, of one run and of the optimization loop crunja is built
  for.
- Tests marked `slow` are left out by default; `pytest -m ""` runs them all.
