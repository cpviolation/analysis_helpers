"""Tests for the pure-Python parsing/checking of RooArgSet.writeToFile() output.

The sample lines below were produced by ROOT's ``RooArgSet.writeToFile``.
"""
import math

import numpy as np
import pandas as pd
import pytest

import hepbox.fit as fit

SAMPLE = """\
x =  0.50000 L(0 - 10) B(50) // [GeV]
mean =  5.0000 +/- 0.12000 L(0 - 10) // [MeV]
sigma =  0.000010000 +/- 0.0000023000 L(0 - 1) // [Counts]
cst =  3.0000 C L(-INF - +INF) 
asy =  1.0000 +/-  (-0.20000, 0.30000) L(0 - 2) // [[degC]]
edge =  9.9900 +/- 0.00500 L(0 - 10) // [a=b]
FitStatus : 0
CovQuality : 3
BlindStr : none
"""


@pytest.fixture
def fu():
    return fit.FitUtils(_name="unit-test")


@pytest.fixture
def results_file(tmp_path):
    p = tmp_path / "res.txt"
    p.write_text(SAMPLE)
    return str(p)


def test_decode_plain_variable_with_error_and_unit(fu):
    d = fu.decodeResLine("mean =  5.0000 +/- 0.12000 L(0 - 10) // [MeV]")
    assert d["name"] == "mean"
    assert d["val"] == 5.0 and d["err"] == 0.12
    assert d["range"] == [0.0, 10.0]
    assert d["attributes"] == {"constant": False, "unit": "MeV"}


def test_unit_containing_capital_c_is_not_a_constant_flag(fu):
    assert fu.decodeResLine("sigma =  0.000010000 +/- 0.0000023000 L(0 - 1) // [Counts]")["attributes"]["constant"] is False
    assert fu.decodeResLine("asy =  1.0000 +/-  (-0.2, 0.3) L(0 - 2) // [[degC]]")["attributes"]["constant"] is False


def test_constant_flag_and_infinite_range(fu):
    d = fu.decodeResLine("cst =  3.0000 C L(-INF - +INF) ")
    assert d["attributes"]["constant"] is True
    assert d["range"] == [-math.inf, math.inf]
    assert "err" not in d


def test_observable_with_bins(fu):
    d = fu.decodeResLine("x =  0.50000 L(0 - 10) B(50) // [GeV]")
    assert d["attributes"]["bins"] == 50 and "err" not in d


def test_asymmetric_errors_including_exponents(fu):
    d = fu.decodeResLine("asy =  1.0000 +/-  (-0.20000, 0.30000) L(0 - 2) // [[degC]]")
    assert d["err"] == [-0.2, 0.3]
    d = fu.decodeResLine("asy =  1.0 +/-  (-1.2e-05, 3E+02) L(0 - 2)")
    assert d["err"] == [-1.2e-05, 300.0]


def test_equals_sign_in_unit_does_not_break_parsing(fu):
    d = fu.decodeResLine("edge =  9.9900 +/- 0.00500 L(0 - 10) // [a=b]")
    assert d["val"] == 9.99 and d["err"] == 0.005
    assert d["attributes"]["unit"] == "a=b"


def test_lines_without_equals_are_ignored(fu):
    assert fu.decodeResLine("FitStatus : 0") is None


def test_results_to_dictionary_classifies_entries(fu, results_file):
    d = fu.resultsToDictionary(results_file)
    assert set(d["variables"]) == {"mean", "sigma", "asy", "edge"}
    assert set(d["constants"]) == {"cst"}
    assert set(d["observables"]) == {"x"}
    assert d["status"] == {"FitStatus": "0", "CovQuality": "3"}
    assert d["blind"] == "none"


def test_test_variable_flags_values_near_the_range_edge(fu, results_file):
    d = fu.resultsToDictionary(results_file)
    assert fu.testVariable(d["variables"]["mean"]) == ""
    assert "edge may go outside" in fu.testVariable(d["variables"]["edge"])
    assert fu.testVariables(d) is False


def test_test_variable_asymmetric_error_uses_magnitude_of_low_error(fu):
    ok = {"name": "a", "val": 1.0, "err": [-0.1, 0.1], "range": [0.0, 2.0]}
    assert fu.testVariable(ok) == ""
    # lower edge: 1.0 - 3*0.5 = -0.5 < 0 must be flagged (previously never flagged)
    low = {"name": "a", "val": 1.0, "err": [-0.5, 0.1], "range": [0.0, 2.0]}
    assert "may go outside" in fu.testVariable(low)
    high = {"name": "a", "val": 1.0, "err": [-0.1, 0.5], "range": [0.0, 2.0]}
    assert "may go outside" in fu.testVariable(high)


def test_check_variable_codes_and_guards(fu):
    mid = {"name": "m", "val": 5.0, "err": 0.1, "range": [0.0, 10.0]}
    assert fu.check_variable(mid) == 0
    near = {"name": "m", "val": 9.95, "err": 0.01, "range": [0.0, 10.0]}
    assert fu.check_variable(near) == 1
    wide = {"name": "m", "val": 5.0, "err": 3.0, "range": [0.0, 10.0]}
    assert fu.check_variable(wide) == 2
    both = {"name": "m", "val": 9.95, "err": 0.1, "range": [0.0, 10.0]}
    assert fu.check_variable(both) == 3
    # guards: no error, no range, infinite range, asymmetric error
    assert fu.check_variable({"name": "c", "val": 1.0, "range": [0.0, 1.0]}) == 0
    assert fu.check_variable({"name": "c", "val": 1.0, "err": 0.1, "range": None}) == 0
    assert fu.check_variable({"name": "c", "val": 1.0, "err": 0.1, "range": [-math.inf, math.inf]}) == 0
    assert fu.check_variable({"name": "a", "val": 1.0, "err": [-0.7, 0.1], "range": [0.0, 10.0]}) == 2


def test_is_good_fit_from_status(fu, tmp_path, results_file):
    assert fu.IsGoodFit(results_file) is True
    bad = tmp_path / "bad.txt"
    bad.write_text(SAMPLE.replace("CovQuality : 3", "CovQuality : 1"))
    assert fu.IsGoodFit(str(bad)) is False
    missing = tmp_path / "nostatus.txt"
    missing.write_text("mean =  5.0000 +/- 0.12000 L(0 - 10)\n")
    assert fu.IsGoodFit(str(missing)) is False  # previously KeyError
    assert fu.IsGoodFit(str(tmp_path / "does_not_exist.txt")) is False


def _analyser(tmp_path, n=3):
    files = []
    for i in range(n):
        p = tmp_path / f"r{i}.txt"
        p.write_text(SAMPLE.replace("5.0000", f"{5 + i * 0.1:.4f}"))
        files.append(str(p))
    return fit.FitAnalyser(files, fit.FitUtils(_name="unit-test")), files


def test_fit_analyser_dataframe_and_value_columns(tmp_path):
    an, files = _analyser(tmp_path)
    assert list(an.df["file_path"]) == files
    assert {"mean", "mean_err", "sigma", "sigma_err"} <= set(an.df.columns)
    assert "mean_err" not in an._value_columns() and "mean" in an._value_columns()


def test_value_columns_keep_names_containing_err(tmp_path):
    an, _ = _analyser(tmp_path, 2)
    an.df["mass_err_scale"] = [1.0, 2.0]
    assert "mass_err_scale" in an._value_columns()


def test_identify_outliers_warns_when_no_outlier_is_possible(tmp_path):
    an, _ = _analyser(tmp_path, 4)
    with pytest.warns(RuntimeWarning, match="no outlier can be identified"):
        assert an.identify_outliers("mean").empty
    with pytest.raises(ValueError):
        an.identify_outliers("nope")


def test_identify_outliers_finds_a_clear_outlier():
    an = fit.FitAnalyser([], fit.FitUtils(_name="unit-test"))
    vals = [1.0] * 40 + [100.0]
    an.df = pd.DataFrame({"file_path": [f"f{i}" for i in range(41)], "p": vals})
    out = an.identify_outliers("p", threshold=5)
    assert out["file_path"].tolist() == ["f40"]


def test_plot_variable_distributions_with_no_fits_returns_none():
    an = fit.FitAnalyser([], fit.FitUtils(_name="unit-test"))
    assert an.plot_variable_distributions() == (None, None)


def test_search_variables_close_to_boundaries(tmp_path):
    an, files = _analyser(tmp_path, 2)
    # 'edge' is within 1% of its upper bound (code 1) but 2 sigma stays inside
    assert an.search_variables_close_to_boundaries(z=2.0, level=1) == {}
    found = an.search_variables_close_to_boundaries(z=2.0, level=0)
    assert set(found) == set(files)
    assert ("edge", 1) in found[files[0]]


@pytest.mark.skipif(not fit._HAS_ROOT, reason="PyROOT not available")
def test_parse_file_written_by_roofit(fu, tmp_path):
    r = fit.r
    x = r.RooRealVar("x", "x", 0.5, 0, 10, "GeV")
    x.setBins(50)
    m = r.RooRealVar("mean", "mean", 5.0, 0, 10, "MeV")
    m.setError(0.12)
    s = r.RooRealVar("sigma", "sigma", 1e-5, 0, 1, "Counts")
    s.setError(2.3e-6)
    c = r.RooRealVar("cst", "cst", 3.0)
    c.setConstant(True)
    a = r.RooRealVar("asy", "asy", 1.0, 0, 2, "[degC]")
    a.setError(0.1)
    a.setAsymError(-0.2, 0.3)
    path = str(tmp_path / "roofit.txt")
    r.RooArgSet(x, m, s, c, a).writeToFile(path)
    d = fu.resultsToDictionary(path)
    assert set(d["variables"]) == {"mean", "sigma", "asy"}
    assert set(d["constants"]) == {"cst"} and set(d["observables"]) == {"x"}
    assert d["variables"]["mean"]["err"] == pytest.approx(0.12)
    assert d["variables"]["asy"]["err"] == pytest.approx([-0.2, 0.3])
    assert d["variables"]["sigma"]["attributes"]["constant"] is False
    assert d["observables"]["x"]["attributes"]["bins"] == 50


# --- tables written by FitUtils.SaveFitResults (issue #28) -------------------

TABLE_SHORT = """
\t  r.RooFitResult: minimized FCN value: -1234.500000, estimated distance to minimum: 1.2e-05
\t                covariance matrix quality: Full, accurate covariance matrix
\t                Status : MINIMIZE = 0 HESSE = 0 

\t    Floating Parameter    FinalValue +/-  Error   
\t  --------------------  --------------------------
\t                  mean    5.0000e+00 +/- 1.20e-01
\t                 sigma    1.0000e-02 +/- 2.30e-03

"""

TABLE_VERBOSE = """
\t  r.RooFitResult: minimized FCN value: -10.000000, estimated distance to minimum: 3.4e-03
\t                covariance matrix quality: Approximation only, not accurate
\t                Status : MINIMIZE = 4 HESSE = 0 

\t    Constant Parameter    Value     
\t  --------------------  ------------
\t                   cst    3.0000e+00

\t    Floating Parameter  InitialValue    FinalValue +/-  Error     GblCorr.
\t  --------------------  ------------  --------------------------  --------
\t                  mean    4.0000e+00\t    5.0000e+00 +/- 1.20e-01  0.512345
\t                 sigma    1.0000e-02\t    2.0000e-02 +/- 2.30e-03  <none>

"""

TABLE_ASYM = """
\t  r.RooFitResult: minimized FCN value: 1.000000, estimated distance to minimum: 1.0e-06
\t                covariance matrix quality: Full, accurate covariance matrix
\t                Status : MINIMIZE = 0 MINOS = 0 

\t    Floating Parameter  InitialValue    FinalValue (+HiError,-LoError)    GblCorr.
\t  --------------------  ------------  ----------------------------------  --------
\t                  mean    4.0000e+00\t    5.0000e+00+3.00e-01, -2.00e-01  0.100000
\t                 sigma    1.0000e-02\t    2.0000e-02        +/- 2.30e-03  0.200000

"""


def _write(tmp_path, text):
    p = tmp_path / "table.res"
    p.write_text(text)
    return str(p)


def test_table_short_format(fu, tmp_path):
    d = fu.resultsToDictionary(_write(tmp_path, TABLE_SHORT))
    assert d["variables"]["mean"]["val"] == 5.0 and d["variables"]["mean"]["err"] == 0.12
    assert d["variables"]["sigma"]["err"] == pytest.approx(2.3e-3)
    assert d["variables"]["mean"]["range"] is None
    assert d["status"] == {"EDM": "1.20e-05", "CovQuality": "3", "FitStatus": "0"}
    assert d["constants"] == {} and d["blind"] is None


def test_table_verbose_format_with_constants(fu, tmp_path):
    d = fu.resultsToDictionary(_write(tmp_path, TABLE_VERBOSE))
    assert d["constants"]["cst"]["val"] == 3.0 and d["constants"]["cst"]["attributes"]["constant"]
    assert d["variables"]["mean"]["val"] == 5.0 and d["variables"]["mean"]["err"] == 0.12
    assert d["variables"]["sigma"]["val"] == 0.02
    assert d["status"]["FitStatus"] == "4" and d["status"]["CovQuality"] == "1"


def test_table_asymmetric_errors_are_low_negative_high_positive(fu, tmp_path):
    d = fu.resultsToDictionary(_write(tmp_path, TABLE_ASYM))
    assert d["variables"]["mean"]["err"] == [-0.2, 0.3]
    assert d["variables"]["sigma"]["err"] == pytest.approx(2.3e-3)


def test_table_is_good_fit_and_problem_search(fu, tmp_path):
    good = _write(tmp_path, TABLE_SHORT)
    assert fu.IsGoodFit(good) is True
    assert fu.searchForFitProblems(good) is True
    bad = tmp_path / "bad.res"
    bad.write_text(TABLE_VERBOSE)
    assert fu.IsGoodFit(str(bad)) is False


def test_writetofile_format_is_still_detected(fu, results_file):
    d = fu.resultsToDictionary(results_file)
    assert d["status"]["FitStatus"] == "0" and d["variables"]["mean"]["range"] == [0.0, 10.0]


# --- the LHCb2 style is not applied at import time (issue #33) ---------------

def test_importing_fit_does_not_change_the_matplotlib_style():
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import matplotlib
        matplotlib.use("Agg")
        before = dict(matplotlib.rcParams)
        import hepbox.fit
        after = dict(matplotlib.rcParams)
        assert before == after, [k for k in before if before[k] != after[k]]
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_use_lhcb_style_sets_the_global_style():
    import matplotlib as mpl
    import hepbox
    with mpl.rc_context():
        before = dict(mpl.rcParams)
        hepbox.use_lhcb_style()
        assert dict(mpl.rcParams) != before
