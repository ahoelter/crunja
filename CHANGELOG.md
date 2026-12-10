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
- Derivatives: the `diff` blocks `explicit_o2`, `explicit_o4` and `explicit_o6` are
  explicit central differences of order 2, 4 and 6 (Lele, 1992; Hölter et al., 2024,
  Appendix), as in CRUNA; the derivative along an axis with a single grid point is
  zero.
- Filters: the `filter` blocks `gaitonde_visbal_o2` to `gaitonde_visbal_o10` are the
  explicit filters of order 2 to 10 (Gaitonde and Visbal, 2000, Table 1) at `alpha = 0`,
  as in CRUNA; other values of `alpha` are refused until the implicit filter exists.
  Nothing is filtered along an axis with a single grid point.
