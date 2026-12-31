"""Sphinx configuration of the telescopic documentation."""

import os
import sys
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.ext.autosummary.generate import find_autosummary_in_files

import telescopic

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))
# The plot style of every executed page, written by _scripts/brand.py; the notebook
# kernels inherit it from the environment.
os.environ["MATPLOTLIBRC"] = str(DOCS / "matplotlibrc")
# The kernels run this file before the first cell, as IPython runs PYTHONSTARTUP.
os.environ["PYTHONSTARTUP"] = str(DOCS / "notebook_startup.py")
# The modules that pages import to share code, such as the data of the line fit.
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, (str(DOCS / "_helpers"), os.environ.get("PYTHONPATH")))
)

project = "telescopic"
author = "Joshua S. Speagle"
copyright = "2026, Joshua S. Speagle"
release = telescopic.__version__
version = release

extensions = [
    "telescopic_theme",
    "myst_nb",
    "numpydoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

myst_enable_extensions = ["amsmath", "colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

# Tutorials are MyST notebooks executed at every build, since a cache keyed on their cells
# would keep outputs computed by an older package; a failing cell fails the build. A local
# build working on prose or styling may reuse the cache or skip execution instead.
nb_execution_mode = os.environ.get("TELESCOPIC_DOCS_EXECUTE", "force")
if nb_execution_mode not in ("force", "cache", "off"):
    raise ValueError(
        f"TELESCOPIC_DOCS_EXECUTE must be 'force', 'cache' or 'off', not {nb_execution_mode!r}"
    )
nb_execution_timeout = 300
nb_execution_raise_on_error = True
# Consecutive printed lines of a cell show as one output.
nb_merge_streams = True

# The API reference is docs/api.md, an index whose autosummary tables generate a page for
# each class, function and module that they list, into docs/api/ at every build, after
# deleting the pages that they no longer list; the pages are not committed. A module's
# page shows the names of its __all__.
templates_path = ["_templates"]
autosummary_ignore_module_all = False
# The outline of a class's page lists its methods without repeating the class's name.
toc_object_entries_show_parents = "hide"

numpydoc_show_class_members = False
# A parameter missing from a docstring's Parameters section (check PR01), or listed there
# without a description (PR07), fails the build, with two exceptions. A class with
# Attributes and no Parameters, such as Estimate, documents its fields there, since users
# read them rather than pass them. And Draws, whose constructor only the engine and the
# testing module call, is excluded.
numpydoc_validation_checks = {"PR01", "PR07"}
numpydoc_validation_overrides = {"PR01": [r"(?ms)\A(?!.*^\s*Parameters$).*^\s*Attributes$"]}
numpydoc_validation_exclude = {r"\.Draws$"}
# Signatures show names and defaults, one per line once they pass 88 characters; the
# docstrings give the types.
python_maximum_signature_line_length = 88
autodoc_typehints = "none"
# numpydoc links the types of Parameters, Returns and Attributes: the names below, and
# its own list of Python and NumPy names. Other words of a type stay plain text.
numpydoc_xref_param_type = True
numpydoc_xref_ignore = "all"
numpydoc_xref_aliases = {
    "Axes": "matplotlib.axes.Axes",
    "Comparison": "telescopic.testsuite.Comparison",
    "Configuration": "telescopic.Configuration",
    "CouplingReport": "telescopic.testing.CouplingReport",
    "Draws": "telescopic.kernels.Draws",
    "Estimate": "telescopic.Estimate",
    "Issue": "telescopic.diagnostics.Issue",
    "Kernel": "telescopic.kernels.Kernel",
    "PilotRun": "telescopic.tuning.PilotRun",
    "Problem": "telescopic.testsuite.Problem",
    "Reference": "telescopic.testsuite.Reference",
    "Replicates": "telescopic.engine.Replicates",
    "Report": "telescopic.testsuite.Report",
    "Result": "telescopic.Result",
    "Settings": "telescopic.engine.Settings",
    "SignedMeasure": "telescopic.SignedMeasure",
    "State": "telescopic.kernels.State",
    "Summary": "telescopic.Summary",
    "Target": "telescopic.Target",
    "TuningReport": "telescopic.tuning.TuningReport",
    "Warp": "telescopic.warps.Warp",
    "WarpReport": "telescopic.testing.WarpReport",
    # A full name is linked only through an alias that names its role.
    **{
        name: f":class:`{name}`"
        for name in (
            "numpy.random.Generator",
            "numpy.random.SeedSequence",
            "scipy.sparse.csr_array",
            "telescopic.engine.Replicates",
            "telescopic.engine.Settings",
        )
    },
}

# Every cross-reference must resolve.
nitpicky = True

# Sphinx fetches each inventory once. CI fetches them with retries into the directory
# TELESCOPIC_DOCS_INVENTORIES, read first; the site is read when that file is missing.
# Sphinx runs this file in docs/, where a relative path would no longer be the one meant.
_inventories = os.environ.get("TELESCOPIC_DOCS_INVENTORIES")
if _inventories and not os.path.isabs(_inventories):
    raise ValueError(f"TELESCOPIC_DOCS_INVENTORIES must be an absolute path, not {_inventories!r}")
intersphinx_mapping = {
    name: (url, (os.path.join(_inventories, f"{name}.inv"), None) if _inventories else None)
    for name, url in {
        "python": "https://docs.python.org/3",
        "numpy": "https://numpy.org/doc/stable",
        "scipy": "https://docs.scipy.org/doc/scipy",
        "matplotlib": "https://matplotlib.org/stable",
    }.items()
}

# The design records are read in the repository, not on the site.
exclude_patterns = ["_build", "jupyter_execute", "**.ipynb_checkpoints", "design"]

html_theme = "telescopic"
html_theme_path = ["_themes"]
html_theme_options = {"source_repository": "https://github.com/joshspeagle/telescopic"}
html_title = f"telescopic {release}"
# The address of the published site, for each page's canonical link.
html_baseurl = "https://joshspeagle.com/telescopic/"
html_favicon = "_themes/telescopic/static/brand/favicon.svg"
# No template links a page's source and search reads the built pages, so _sources/ would
# only be dead weight.
html_copy_source = False


def _remove_stale_api_pages(app: Sphinx) -> None:
    # A page generated for a name that no table lists any more, after it was removed or
    # renamed, would fail the strict build as included in no toctree.
    listed = {entry.name for entry in find_autosummary_in_files([str(DOCS / "api.md")])}
    for page in (DOCS / "api").glob("*.rst"):
        if page.stem not in listed:
            page.unlink()


def setup(app: Sphinx) -> None:
    # Ahead of autosummary's generation, which runs at the default priority of 500.
    app.connect("builder-inited", _remove_stale_api_pages, priority=400)
