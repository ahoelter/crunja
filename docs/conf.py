"""Configuration of the documentation, built with Sphinx.

Build it with ``uv run --extra docs sphinx-build -W -b html docs docs/_build/html``.
"""

import sys
from dataclasses import dataclass, field
from typing import TypeAliasType

import pybtex.plugin
from pybtex.style.formatting.plain import Style as PlainStyle
from sphinx.pycode import ModuleAnalyzer
from sphinxcontrib.bibtex.plugin import register_plugin
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import (
    AuthorYearReferenceStyle,
)

import crunja

project = "crunja"
copyright = "2026, Arne B. Hölter and crunja contributors"
version = release = crunja.__version__

extensions = [
    "myst_parser",
    "numpydoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx_design",
    "sphinxcontrib.bibtex",
]
myst_enable_extensions = ["dollarmath"]
exclude_patterns = ["_build"]
# A link to a name that has no entry is a warning, also in the docstrings. The names
# below belong to other projects; links to their pages would need the network at every
# build.
nitpicky = True
nitpick_ignore = [
    ("py:class", "jax.Array"),
    ("py:class", "collections.abc.Callable"),
    ("py:class", "collections.abc.Mapping"),
    ("py:class", "collections.abc.Sequence"),
]
templates_path = ["_templates"]

# --- API reference --------------------------------------------------------------------

# One page per module named on the page api, with everything in the module's __all__.
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the docstrings name the types
numpydoc_show_class_members = False
highlight_language = "none"  # indented text in a docstring is a formula, not Python


def skip_named_tuple_fields(app, what, name, obj, skip, options):
    """Leave out the entry "Alias for field number 0" of each field of a named tuple.

    The docstring of the class describes the fields.
    """
    return True if type(obj).__name__ == "_tuplegetter" else None


def add_type_docstrings():
    """Give types such as ``crunja.diff.Diff`` the docstring they have where defined.

    autodoc looks for the docstring of a type only in the module it documents, here
    ``crunja.diff``, but it stands in ``crunja.diff.base``. Without one the type is left
    out.
    """
    modules = {
        name: m for name, m in sys.modules.items() if name.split(".")[0] == "crunja"
    }
    docs = {name: ModuleAnalyzer.for_module(name).find_attr_docs() for name in modules}
    for name, module in modules.items():
        for key, obj in vars(module).items():
            if isinstance(obj, TypeAliasType) and obj.__module__ in modules:
                docs[name]["", key] = docs[obj.__module__]["", obj.__name__]


def setup(app):
    """Connect the functions above to the build."""
    add_type_docstrings()
    app.connect("autodoc-skip-member", skip_named_tuple_fields)


# --- references -----------------------------------------------------------------------

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "short_names"
bibtex_reference_style = "author_year_round"


class ShortNames(PlainStyle):
    """Bibliography sorted by author, with first names as initials: "S. K. Lele"."""

    def __init__(self, **options):
        super().__init__(abbreviate_names=True, **options)


@dataclass
class RoundBrackets(AuthorYearReferenceStyle):
    """Citations in the text such as "Lele (1992)"; the default is "Lele [1992]"."""

    bracket_textual: BracketStyle = field(
        default_factory=lambda: BracketStyle(left="(", right=")")
    )


pybtex.plugin.register_plugin("pybtex.style.formatting", "short_names", ShortNames)
register_plugin(
    "sphinxcontrib.bibtex.style.referencing", "author_year_round", RoundBrackets
)

# --- pages ----------------------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "crunja"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "github_url": "https://github.com/ahoelter/crunja",
    "logo": {
        "image_light": "_static/crunja_logo_black.png",
        "image_dark": "_static/crunja_logo_white.png",
        "text": "crunja",
    },
    "show_prev_next": False,
}
html_show_sourcelink = False
# Pages without subpages would show an empty bar on the left.
html_sidebars = {
    page: [] for page in ("getting_started", "references", "contributing", "history")
}
