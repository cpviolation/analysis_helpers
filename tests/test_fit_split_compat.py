"""The fit module was split in submodules: old import paths must keep working."""
from analysis_helpers import fit, fit_analysis, fit_models


def test_names_are_reexported_from_fit():
    assert fit.WS is fit_models.WS
    assert fit.add_to_workspace is fit_models.WS
    assert fit.FitModels is fit_models.FitModels
    assert fit.FitAnalyser is fit_analysis.FitAnalyser
    assert hasattr(fit, "FitUtils")


def test_fit_analyser_builds_default_fit_utils():
    an = fit.FitAnalyser([], None)
    assert isinstance(an.fu, fit.FitUtils)
