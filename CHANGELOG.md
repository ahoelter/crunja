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
  read their neighbours from, periodically on one device;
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
