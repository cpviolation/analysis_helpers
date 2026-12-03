"""Shared helpers to import PyROOT with a lazy error proxy fallback."""

import warnings


def is_root_available(has_root):
    """Return whether PyROOT is available for the calling module."""
    return has_root


def require_root(has_root, error_message):
    """Raise ImportError with a clear message if PyROOT is not available."""
    if not has_root:
        raise ImportError(error_message)


def import_root_with_proxy(error_message="PyROOT is not available. Install and configure ROOT to use ROOT-dependent fit tools."):
    """Return (ROOT module or proxy, availability flag).

    The proxy defers the ImportError until a ROOT attribute is accessed.
    """
    try:
        import ROOT as r  # type: ignore[import-not-found]

        return r, True
    except ImportError as exc:
        # ModuleNotFoundError: ROOT is simply not installed. Any other ImportError
        # means ROOT is present but broken (missing shared library, ABI mismatch):
        # keep the package importable for pure-uproot use, but say why.
        if not isinstance(exc, ModuleNotFoundError) or exc.name not in (None, "ROOT"):
            warnings.warn(f"PyROOT was found but could not be imported: {exc}", RuntimeWarning)

        class _MissingROOT:
            """Proxy that raises a clear error only when ROOT-backed code is used."""

            def __getattr__(self, name):
                # dunder lookups (hasattr, inspect, pickle, mock, IDEs...) must see a
                # normal AttributeError instead of the ROOT ImportError
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                raise ImportError(error_message)

        return _MissingROOT(), False
