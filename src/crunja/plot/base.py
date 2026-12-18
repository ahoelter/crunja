"""What all plots share: matplotlib, imported only when a plot is made, and LaTeX."""

from typing import Any

__all__ = ["use_latex"]


def _pyplot() -> Any:
    """Return ``matplotlib.pyplot``, or say how to install it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            'the plots of crunja need matplotlib: pip install "crunja[plot]"'
        ) from err
    return plt


def use_latex(font_size: float | None = None) -> None:
    """Draw the text of all following plots with LaTeX, as in a publication.

    It sets the matplotlib settings ``text.usetex`` and ``text.latex.preamble``
    (replaced by one that loads ``amsmath``) and, if given, ``font.size``; nothing
    else. A LaTeX installation is needed. Use ``matplotlib.rc_context`` to limit the
    change to a part of a script.

    Parameters
    ----------
    font_size : float, optional
        Font size in points; unchanged by default.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    plt = _pyplot()
    plt.rc("text", usetex=True)
    plt.rc("text.latex", preamble=r"\usepackage{amsmath}")
    if font_size is not None:
        plt.rc("font", size=font_size)
