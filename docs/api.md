# API reference

`import crunja` gives the functions for a run; everything else is in the modules below.

## Runs

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja
   crunja.settings
   crunja.assembly
   crunja.simulation
   crunja.summary
   crunja.state
```

## Building blocks

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.registry
   crunja.case
```

### Equations

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.equations
   crunja.equations.linear_acoustic_p_u
```

### Derivatives

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.diff
   crunja.diff.explicit_central
```

### Filters

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.filter
   crunja.filter.pade_central
```

### Time steppers

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.time
   crunja.time.rk4
```

### Initial conditions

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.initial_condition
   crunja.initial_condition.gauss_pulse
```

### Edge layer

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.parallelism
   crunja.parallelism.single
```

### Output formats

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.io
   crunja.io.hdf5
```

## Grid

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.geometry
```

## Plots

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.plot
   crunja.plot.slices
```

## Command line

```{eval-rst}
.. autosummary::
   :toctree: generated

   crunja.cli
   crunja.cli.run
   crunja.cli.plot
```
