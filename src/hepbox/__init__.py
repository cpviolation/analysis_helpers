"""Public package API for hepbox.

Importing the package is cheap: heavy dependencies (ROOT, uproot, pandas,
matplotlib) are only imported when a submodule that needs them is first used.
Submodules stay reachable as attributes (``hepbox.fit``, ...).
"""

import importlib

try:
    from ._cpp import evaluate_threshold, evaluate_threshold_dacp
except ImportError:  # pragma: no cover - optional native extension
    evaluate_threshold = None
    evaluate_threshold_dacp = None

__all__ = [
    "is_root_available",
    "require_root",
    "use_lhcb_style",
    "evaluate_threshold",
    "evaluate_threshold_dacp",
]

_SUBMODULES = frozenset({
    "asymmetry", "binning", "dalitz", "efficiency", "fit", "io", "kinematics",
    "phasespace", "plotting", "root_helpers", "selection_metrics", "statistics",
    "utils",
})


def is_root_available():
    """Return whether PyROOT can be imported."""
    from .root_helpers import is_root_available as _impl
    return _impl()


def use_lhcb_style():
    """Set the mplhep ``LHCb2`` style for the whole matplotlib session.

    Importing ``hepbox.fit`` no longer does this. ``plotFitAndResidualsMPL`` applies
    the style to its own figure only; call this to get it for every plot.
    """
    import mplhep
    mplhep.style.use("LHCb2")


def require_root():
    """Raise a clear exception if PyROOT is not available."""
    from .root_helpers import require_root as _impl
    _impl()


def __getattr__(name):
    # lazily expose submodules, so ``import hepbox; hepbox.fit`` still works
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
