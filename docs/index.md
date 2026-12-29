# crunja

crunja is a finite-difference time-domain framework for acoustics and fluid dynamics,
written in Python with [JAX](https://docs.jax.dev). It is a new version of the Fortran
toolkit [CRUNA](https://github.com/cruna-toolkit/public). The same code runs on CPUs and
GPUs, and JAX can differentiate a whole simulation, which is the basis for
gradient-based optimization.

crunja is at an early stage. Version 0.1.0 computes linear acoustics in a box that is
periodic in every direction. The
[roadmap](https://github.com/ahoelter/crunja/issues/26) lists what follows.

````{grid} 1 2 2 2
:gutter: 4

```{grid-item-card} Getting started
:link: getting_started
:link-type: doc
:text-align: center

{fas}`rocket;fa-4x sd-text-primary`

Install crunja, run the first case, write a settings file.
```

```{grid-item-card} API reference
:link: api
:link-type: doc
:text-align: center

{fas}`code;fa-4x sd-text-primary`

Every function and building block, from the docstrings.
```

```{grid-item-card} References
:link: references
:link-type: doc
:text-align: center

{fas}`book;fa-4x sd-text-primary`

The implemented methods, their sources and the matching CRUNA files.
```

```{grid-item-card} Contributing
:link: contributing
:link-type: doc
:text-align: center

{fas}`pencil;fa-4x sd-text-primary`

Report an error or suggest a feature.
```
````

```{image} _static/crunja_loop_light.svg
:class: only-light mb-3
:alt: The loop of a gradient-based optimization with crunja
:width: 100%
```

```{image} _static/crunja_loop_dark.svg
:class: only-dark mb-3
:alt: The loop of a gradient-based optimization with crunja
:width: 100%
```

*What crunja is built for.* A setup is computed forward in time to a solution $q$. The
objective $J$ compares it with a target state $q_\mathrm{ref}$. Automatic
differentiation goes backward through the same time steps and gives the gradient
$\nabla J$, which improves the setup until the loop converges. Blue: the forward
computation; red: the gradient. The dashed parts are planned; so far JAX can
differentiate the time steps of {py:func}`crunja.advance`.

```{toctree}
:hidden:

getting_started
api
references
contributing
history
```
