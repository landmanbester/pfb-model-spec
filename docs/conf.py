"""Sphinx configuration: every page is generated.

The home page comes from ``README.md``, the command reference from the Typer app's help strings, the
Python reference from docstrings, and the glossary from ``GLOSSARY.md``. Pages under ``docs/`` only
arrange them.
"""

import os
import sys
from importlib.metadata import version as package_version
from pathlib import Path

from sphinx.application import Sphinx

# --- Project settings: fill these in --------------------------------------------------------------
PROJECT = "pfb-model-spec"  # distribution name, as in pyproject.toml
AUTHOR = "landmanbester"
REPO = "https://github.com/landmanbester/pfb-model-spec"  # README links to repo files are rewritten to point here
# Heavy or platform-only imports autodoc should fake (GPU stacks, compiled extensions). Keep the
# matching --no-install-package flags in .readthedocs.yaml and the CI docs step in sync with this.
MOCK_IMPORTS: list[str] = []
# -------------------------------------------------------------------------------------------------

DOCS = Path(__file__).parent
sys.path.insert(0, str(DOCS))
import command_page  # noqa: E402  (lives next to this file)
import glossary_page  # noqa: E402
import readme_page  # noqa: E402

readme_page.write(DOCS.parent / "README.md", DOCS / "readme.md", REPO)

from pfb_model_spec.cli import app  # noqa: E402

command_page.write(app, "pfbspec", DOCS / "reference" / "command.md")
glossary_page.write(DOCS.parent / "GLOSSARY.md", DOCS / "glossary.md")

project = PROJECT
author = AUTHOR
release = package_version(PROJECT)
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_llms_txt",
    "field_tables",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
# The docs are a quick read for people: only these pages build. Agent records under docs/ (ADRs, design
# notes, plans, wikis, whatever the folder is called) stay out without being named. readme.md is not
# listed: index.md includes it. Add a page here only when the user asks for one (a tutorial, a how-to).
include_patterns = ["index.md", "glossary.md", "reference/**"]
exclude_patterns = ["_build"]
templates_path = ["_templates"]

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True, "ignore-module-all": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Show defaults as written (``xp=np``), not as their repr (which can leak a path on the build machine).
autodoc_preserve_defaults = True
autodoc_mock_imports = MOCK_IMPORTS
napoleon_google_docstring = True
napoleon_numpy_docstring = False
# A class's "Attributes:" section becomes one Variables table (field_tables.py) instead of an entry per
# attribute, which would duplicate the entries autodoc writes for NamedTuple fields.
napoleon_use_ivar = True

# Link the types in signatures to their own docs. Add the libraries the API's signatures mention.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}

html_theme = "furo"
html_title = f"{PROJECT} {release}"
html_show_sphinx = False
html_static_path = ["_static"]
html_css_files = ["tables.css"]
# Furo shows API names in red; dark green and purple are calmer.
html_theme_options = {
    "light_css_variables": {"color-api-pre-name": "#2e6b3a", "color-api-name": "#6a3d9a"},
    "dark_css_variables": {"color-api-pre-name": "#8fcf9b", "color-api-name": "#c9a7ef"},
}
# Read the Docs sets the canonical URL, so llms.txt links resolve to the published version.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")


def _skip_field_aliases(app: Sphinx, what: str, name: str, obj: object, skip: bool, options: object) -> bool | None:
    """Leave out NamedTuple fields' "Alias for field number N" entries: the Attributes table covers them."""
    return True if (getattr(obj, "__doc__", None) or "").startswith("Alias for field number") else None


def setup(app: Sphinx) -> None:
    app.connect("autodoc-skip-member", _skip_field_aliases)
