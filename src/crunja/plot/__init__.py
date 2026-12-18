r"""Plots of the output of a run.

The functions take the run folder and read what they show from it, so they also work
while the run is writing it: they show the newest complete snapshot. They draw into
axes of matplotlib and return them; showing or saving the figure is left to the
caller, so several plots fit into one figure.

Labels are written in LaTeX notation, such as ``$x_1\mathrm{~in~m}$``. matplotlib
draws them with its own mathematical text, or with LaTeX after :func:`use_latex`.

- :func:`plot_slice`: a plane through a stored field (:mod:`crunja.plot.slices`).
- :func:`use_latex`: text of the following plots drawn with LaTeX.

matplotlib is needed only here; it is installed with ``pip install "crunja[plot]"``.
"""

from crunja.plot.base import use_latex
from crunja.plot.slices import plot_slice

__all__ = ["plot_slice", "use_latex"]
