"""Public package API for analysis_helpers.

Importing the package is cheap: heavy dependencies (ROOT, uproot, pandas,
matplotlib) are only imported when a submodule that needs them is first used.
Submodules stay reachable as attributes (``analysis_helpers.fit``, ...).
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


def require_root():
    """Raise a clear exception if PyROOT is not available."""
    from .root_helpers import require_root as _impl
    _impl()


def __getattr__(name):
    # lazily expose submodules, so ``import analysis_helpers; analysis_helpers.fit`` still works
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
