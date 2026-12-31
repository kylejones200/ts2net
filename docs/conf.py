# Configuration file for the Sphinx documentation builder.
from __future__ import annotations

from datetime import datetime

# The API pages document the installed package. The source tree has no compiled
# core, so putting it on the path left every API page empty. A missing install
# stops the build here instead.
import ts2net

release = ts2net.__version__

# -- Project information -----------------------------------------------------
project = "ts2net"
author = "Kyle T. Jones"
copyright = f"{datetime.now():%Y}, {author}"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist"]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
# Fields of several classes share names such as start and path
suppress_warnings = ["ref.python"]

templates_path = ["_templates"]
exclude_patterns: list[str] = [
    "**.ipynb_checkpoints",
    "audits/**",
    "benchmarks/**",
    "method_references.md",
]

# -- Options for HTML output -------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_title = f"ts2net {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": True,
    "navigation_depth": 3,
    "titles_only": False,
}
html_context = {
    "display_github": True,
    "github_user": "kylejones200",
    "github_repo": "ts2net",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
