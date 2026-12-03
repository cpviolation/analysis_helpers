"""RooFit-dependent tests of fit.py; skipped when PyROOT is not available."""
import warnings

import numpy as np
import pytest

import hepbox.fit as fit

pytestmark = pytest.mark.skipif(not fit._HAS_ROOT, reason="PyROOT not available")


@pytest.fixture(autouse=True)
def quiet_roofit():
    r = fit.r
    r.gROOT.SetBatch(True)
    r.RooMsgService.instance().setGlobalKillBelow(r.RooFit.FATAL)
    yield
    r.RooMsgService.instance().reset()


@pytest.fixture
def fu():
    return fit.FitUtils(_name="unit-test")


def build(n=2000, weighted=False, seed=1):
    r = fit.r
    x = r.RooRealVar("x", "x", 0, 10)
    mean = r.RooRealVar("mean", "mean", 5, 4, 6)
    sig = r.RooRealVar("sig", "sig", 0.5, 0.1, 2)
    gs = r.RooGaussian("gs", "gs", x, mean, sig)
    k = r.RooRealVar("k", "k", -0.3, -1, 0)
    ex = r.RooExponential("ex", "ex", x, k)
    ns = r.RooRealVar("ns", "ns", n * 0.4, 0, n * 3)
    nb = r.RooRealVar("nb", "nb", n * 0.6, 0, n * 3)
    model = r.RooAddPdf("model", "model", r.RooArgList(gs, ex), r.RooArgList(ns, nb))
    rng = np.random.default_rng(seed)
    xs = np.concatenate([rng.normal(5, 0.5, int(n * 0.4)), rng.exponential(1 / 0.3, int(n * 0.6))])
    xs = xs[(xs > 0) & (xs < 10)]
    if weighted:
        w = r.RooRealVar("w", "w", 0, 100)
        data = r.RooDataSet("d", "d", r.RooArgSet(x, w), r.RooFit.WeightVar(w))
        for v in xs:
            x.setVal(v)
            data.add(r.RooArgSet(x, w), float(rng.uniform(0.5, 1.5)))
    else:
        data = r.RooDataSet("d", "d", r.RooArgSet(x))
        for v in xs:
            x.setVal(v)
            data.add(r.RooArgSet(x))
    # keep every RooFit object alive together with the model and the data
    return dict(x=x, mean=mean, sig=sig, gs=gs, k=k, ex=ex, ns=ns, nb=nb, model=model, data=data)


def test_fit_to_data_alt_default_matches_extended_fit(fu):
    ref = build()
    fu.fitToData(ref["model"], ref["data"], kSilent=True)
    alt = build()
    res = fu.fitToDataAlt(alt["model"], alt["data"], kSilent=True)
    assert res.status() == 0
    # before the fix Extended(False) was forced: yield errors were ~100x too large
    assert alt["ns"].getError() == pytest.approx(ref["ns"].getError(), rel=0.05)
    assert alt["ns"].getError() < 100


def test_fit_to_data_alt_explicit_extended_flag_is_respected(fu):
    m = build()
    res = fu.fitToDataAlt(m["model"], m["data"], kExtended=True, kSilent=True)
    assert res.status() == 0
    assert m["ns"].getError() < 100


def test_fit_runs_and_matches_fit_to_data(fu):
    ref = build()
    fu.fitToData(ref["model"], ref["data"], kSilent=True)
    for silent in (False, True):
        m = build()
        res = fu.Fit(m["model"], m["data"], kSilent=silent)
        assert res.status() == 0 and res.covQual() == 3
        assert m["ns"].getVal() == pytest.approx(ref["ns"].getVal(), rel=0.02)
        assert m["ns"].getError() == pytest.approx(ref["ns"].getError(), rel=0.05)


def test_fit_chi2_on_binned_data(fu):
    r = fit.r
    m = build()
    m["x"].setBins(50)
    dh = r.RooDataHist("dh", "dh", r.RooArgSet(m["x"]), m["data"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # binned data: no weight warning
        res = fu.Fit(m["model"], dh, kChi=True, kSilent=True)
    assert res is not None and res.status() == 0
    # chi2 needs binned data: unbinned data is rejected, not an exception
    assert fu.Fit(m["model"], m["data"], kChi=True, kSilent=True) is None


def test_weighted_data_without_error_correction_warns(fu):
    r = fit.r
    m = build(weighted=True)
    with pytest.warns(RuntimeWarning, match="weighted"):
        fu.fitToData(m["model"], m["data"], kSilent=True)
    m = build(weighted=True)
    with pytest.warns(RuntimeWarning, match="weighted"):
        fu.Fit(m["model"], m["data"], kSilent=True)
    # with the option no warning is raised
    m = build(weighted=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fu.fitToData(m["model"], m["data"], roofit_options=[r.RooFit.SumW2Error(True)], kSilent=True)
        m2 = build(weighted=True)
        fu.fitToDataAlt(m2["model"], m2["data"], kSilent=True)


def test_get_observable_raises_for_missing_observable():
    r = fit.r
    fm = fit.FitModels(_name="unit-test")
    ws = r.RooWorkspace("w", "w")
    ws.factory("x[0,10]")
    assert fm.GetObservable(ws, "x").GetName() == "x"
    with pytest.raises(ValueError, match="nope"):
        fm.GetObservable(ws, "nope")


def test_get_workspace_from_file(fu, tmp_path):
    r = fit.r
    m = build()
    ws = r.RooWorkspace("w", "w")
    getattr(ws, "import")(m["model"])
    path = str(tmp_path / "ws.root")
    ws.writeToFile(path)
    got = fu.GetWorkspaceFromFile("w", path)
    assert got.pdf("model").GetName() == "model"
    with pytest.raises(ValueError, match="nope"):
        fu.GetWorkspaceFromFile("nope", path)
    with pytest.raises(OSError):
        fu.GetWorkspaceFromFile("w", str(tmp_path / "missing.root"))


@pytest.mark.parametrize("kind", ["RooDataSet", "RooDataHist"])
def test_combine_datasets(fu, kind):
    r = fit.r
    x = r.RooRealVar("x", "x", 0, 10)
    x.setBins(10)
    cat = r.RooCategory("cat", "cat")
    cat.defineType("a")
    cat.defineType("b")
    dsets = {}
    for key, n in (("a", 5), ("b", 3)):
        ds = r.RooDataSet("d" + key, "d" + key, r.RooArgSet(x))
        for i in range(n):
            x.setVal(i + 0.5)
            ds.add(r.RooArgSet(x))
        dsets[key] = ds if kind == "RooDataSet" else r.RooDataHist("h" + key, "h" + key, r.RooArgSet(x), ds)
    combined = fu.CombineDatasets("comb", "combined", [x], cat, dsets)
    assert combined.GetName() == "comb"
    assert combined.sumEntries() == pytest.approx(8)
    assert combined.get().find("cat") is not None


def test_plot_residuals_2d_with_missing_observable_returns_zero(fu):
    m = build()
    assert fu.PlotResiduals2D(m["model"], m["data"], obsNames=["x", "nope"]) == 0
    assert fu.PlotResiduals2D(m["model"], m["data"], obsNames=["x"]) == 0


def test_sweights_restores_message_service_on_failure(fu, monkeypatch):
    r = fit.r
    ws = r.RooWorkspace("w", "w")
    ws.factory("x[0,10]")
    m = build()
    getattr(ws, "import")(m["model"])

    def boom(*a, **k):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(fu, "fitToData", boom)
    assert not r.RooMsgService.instance().silentMode()
    with pytest.raises(RuntimeError, match="fit failed"):
        fu.Sweights(ws, "x", m["data"], "model", pdfs=[], nevs=["ns", "nb"])
    assert not r.RooMsgService.instance().silentMode()


# --- significance / purity (#30) ---------------------------------------------------

def fitted(fu):
    m = build(n=4000)
    res = fu.fitToData(m["model"], m["data"], kSilent=True)
    assert res.status() == 0
    m["res"] = res
    return m


def window_args(m, lo=4.0, hi=6.0):
    return (m["model"], lo, hi, "x", "gs", "ex", "ns", "nb")


def test_significance_default_is_signal_over_its_fit_error_for_any_window(fu):
    m = fitted(fu)
    expected = m["ns"].getVal() / m["ns"].getError()
    for lo, hi in [(4.0, 6.0), (4.8, 5.2), (0.0, 10.0)]:
        s = fu.getSignificance(*window_args(m, lo, hi))
        assert s.getVal() == pytest.approx(expected)
        assert s.getError() == 0.0


def test_significance_legacy_matches_previous_definition(fu):
    m = fitted(fu)
    ev = fu.getIntegralsAndEvents(*window_args(m))
    s = fu.getSignificance(*window_args(m), definition="legacy")
    assert s.getVal() == pytest.approx(ev["Signal"]["value"] / ev["Total"]["error"])
    assert s.getError() == pytest.approx(ev["Signal"]["error"] / ev["Total"]["error"])
    # uncorrelated total error, exactly as before
    f = ev["Total"]["integral"] / m["model"].createIntegral(
        fit.r.RooArgSet(m["x"]), fit.r.RooArgSet(m["x"]), "Full").getVal()
    assert ev["Total"]["error"] == pytest.approx(f * np.hypot(m["ns"].getError(), m["nb"].getError()))
    assert ev["Total"]["correlation"] == 0.0


def test_significance_poisson_is_s_over_sqrt_s_plus_b(fu):
    m = fitted(fu)
    ev = fu.getIntegralsAndEvents(*window_args(m))
    S, B = ev["Signal"]["value"], ev["Background"]["value"]
    s = fu.getSignificance(*window_args(m), definition="poisson")
    assert s.getVal() == pytest.approx(S / np.sqrt(S + B))
    assert s.getError() > 0


def test_total_error_includes_signal_background_correlation(fu):
    m = fitted(fu)
    rho = m["res"].correlation("ns", "nb")
    assert abs(rho) > 0.01  # extended fit: the two yields are correlated
    plain = fu.getIntegralsAndEvents(*window_args(m))
    corr = fu.getIntegralsAndEvents(*window_args(m), fit_result=m["res"])
    assert corr["Total"]["correlation"] == pytest.approx(rho)
    f = plain["Total"]["error"] / np.hypot(m["ns"].getError(), m["nb"].getError())
    expected = f * np.sqrt(m["ns"].getError()**2 + m["nb"].getError()**2
                           + 2 * rho * m["ns"].getError() * m["nb"].getError())
    assert corr["Total"]["error"] == pytest.approx(expected)
    assert (corr["Total"]["error"] < plain["Total"]["error"]) == (rho < 0)


def test_purity_error_with_and_without_correlation(fu):
    m = fitted(fu)
    ev = fu.getIntegralsAndEvents(*window_args(m))
    S, B = ev["Signal"]["value"], ev["Background"]["value"]
    sS, sB = ev["Signal"]["error"], ev["Background"]["error"]
    p0 = fu.getPurity(*window_args(m))
    assert p0.getVal() == pytest.approx(S / (S + B))
    assert p0.getError() == pytest.approx(np.sqrt(sS**2 * B**2 + S**2 * sB**2) / (S + B)**2)
    rho = m["res"].correlation("ns", "nb")
    p1 = fu.getPurity(*window_args(m), fit_result=m["res"])
    expected = np.sqrt(sS**2 * B**2 + S**2 * sB**2 - 2 * rho * S * B * sS * sB) / (S + B)**2
    assert p1.getError() == pytest.approx(expected)
    assert (p1.getError() < p0.getError()) == (rho > 0)


def test_fixed_yield_has_no_correlation(fu):
    m = build(n=4000)
    m["nb"].setConstant(True)  # not floating in the fit result
    res = fu.fitToData(m["model"], m["data"], kSilent=True)
    assert fu._yield_correlation(res, "ns", "nb") == 0.0
    assert fu._yield_correlation(None, "ns", "nb") == 0.0
    ev = fu.getIntegralsAndEvents(*window_args(m), fit_result=res)
    assert ev["Total"]["correlation"] == 0.0


def test_significance_rejects_unknown_definition(fu):
    m = fitted(fu)
    with pytest.raises(ValueError):
        fu.getSignificance(*window_args(m), definition="nonsense")


# --- PlotResiduals2D (#31) ---------------------------------------------------------

def build2d(n=20000, weight=None, seed=3, extended=True):
    """A fitted 2D toy: Gaussian(x) * Exponential(y). Returns every RooFit object (kept alive)."""
    r = fit.r
    x = r.RooRealVar("x2", "x2", 0, 10)
    y = r.RooRealVar("y2", "y2", 0, 10)
    m = r.RooRealVar("m2", "m2", 5, 3, 7)
    s = r.RooRealVar("s2", "s2", 1.2, 0.3, 3)
    k = r.RooRealVar("k2", "k2", -0.25, -1, 0)
    gx = r.RooGaussian("gx2", "gx2", x, m, s)  # keep every component alive: PyROOT frees temporaries
    ey = r.RooExponential("ey2", "ey2", y, k)
    prod = r.RooProdPdf("prod2", "prod2", r.RooArgList(gx, ey))
    N = r.RooRealVar("N2", "N2", n, 0, 1e6)
    model = r.RooExtendPdf("model2", "model2", prod, N) if extended else prod
    r.RooRandom.randomGenerator().SetSeed(seed)
    gen = model.generate(r.RooArgSet(x, y), n)
    if weight is None:
        data = gen
    else:
        w = r.RooRealVar("w2", "w2", 0, 100)
        data = r.RooDataSet("dw2", "dw2", r.RooArgSet(x, y, w), r.RooFit.WeightVar(w))
        for i in range(gen.numEntries()):
            row = gen.get(i)
            x.setVal(row.getRealValue("x2")); y.setVal(row.getRealValue("y2"))
            data.add(r.RooArgSet(x, y, w), weight)
    opts = [r.RooFit.PrintLevel(-1)] + ([r.RooFit.SumW2Error(True)] if weight else [])
    model.fitTo(data, *opts)
    return dict(x=x, y=y, m=m, s=s, k=k, gx=gx, ey=ey, prod=prod, N=N, model=model, gen=gen, data=data)


def hist_to_array(h):
    nx, ny = h.GetNbinsX(), h.GetNbinsY()
    return np.array([[h.GetBinContent(i, j) for j in range(1, ny + 1)] for i in range(1, nx + 1)])


def residuals2d(fu, m, **kw):
    can = fu.PlotResiduals2D(m["model"], m["data"], obsNames=["x2", "y2"], **kw)
    hRes, hDist, hData, hModel = can["extra"][:4]
    return dict(can=can, res=hist_to_array(hRes), data=hist_to_array(hData), model=hist_to_array(hModel))


def test_residuals2d_model_is_scaled_to_the_expected_yield(fu):
    m = build2d()
    o = residuals2d(fu, m)
    assert o["data"].sum() == pytest.approx(m["data"].sumEntries())
    assert o["model"].sum() == pytest.approx(m["N"].getVal(), rel=0.01)
    sel = o["model"] >= 10
    assert abs(o["res"][sel].mean()) < 0.15 and 0.85 < o["res"][sel].std() < 1.15


def test_residuals2d_weighted_data_are_scaled_by_sum_of_weights(fu):
    m = build2d(weight=2.0)
    assert m["data"].sumEntries() == pytest.approx(2 * m["data"].numEntries())
    o = residuals2d(fu, m)
    # before the fix the model was scaled to numEntries: half the data, residuals shifted by ~ +0.9
    assert o["model"].sum() == pytest.approx(m["data"].sumEntries(), rel=0.02)
    sel = o["model"] >= 20  # the same raw-count threshold (10) as without weights
    assert abs(o["res"][sel].mean()) < 0.15
    assert 0.8 < o["res"][sel].std() < 1.2


def test_residuals2d_non_extended_pdf_is_scaled_to_the_data(fu):
    m = build2d(extended=False)
    can = fu.PlotResiduals2D(m["prod"], m["data"], obsNames=["x2", "y2"])
    hData, hModel = can["extra"][2], can["extra"][3]
    assert hModel.Integral() == pytest.approx(hData.Integral(), rel=1e-6)


def test_residuals2d_pearson_is_calibrated_also_with_weights(fu):
    for weight in (None, 2.0):
        m = build2d(weight=weight)
        o = residuals2d(fu, m, residual="pearson")
        sel = o["model"] >= 10 * (weight or 1)
        assert 0.9 < o["res"][sel].std() < 1.1, weight
        assert np.isfinite(o["res"]).all()


def test_residuals2d_oversampling_integrates_the_model_over_the_bin(fu):
    m = build2d()
    coarse = dict(xbins=10, ybins=10, residual="pearson")
    centre = residuals2d(fu, m, oversample=1, **coarse)
    fine = residuals2d(fu, m, oversample=4, **coarse)
    sel = fine["model"] >= 5
    # sampling at the bin centre only broadens the residuals of coarse bins (std ~1.2 vs ~1.0)
    assert abs(fine["res"][sel].std() - 1) < abs(centre["res"][sel].std() - 1)
    assert 0.85 < fine["res"][sel].std() < 1.15


def test_residuals2d_range_restricts_data_and_model_to_the_window(fu):
    m = build2d()
    for v in (m["x"], m["y"]):
        v.setRange("win", 3.0, 7.0)
    o = residuals2d(fu, m, range="win", xbins=20, ybins=20)
    pts = np.array([[m["data"].get(i).getRealValue("x2"), m["data"].get(i).getRealValue("y2")]
                    for i in range(m["data"].numEntries())])
    inside = ((pts >= 3.0) & (pts <= 7.0)).all(axis=1).sum()
    assert o["data"].sum() == pytest.approx(inside, abs=5)
    # the model is the expected yield in the window, not the total
    assert o["model"].sum() == pytest.approx(o["data"].sum(), rel=0.05)
    assert o["model"].sum() < 0.9 * m["N"].getVal()
    sel = o["model"] >= 10
    assert 0.8 < o["res"][sel].std() < 1.2


def test_residuals2d_rejects_bad_arguments(fu):
    m = build2d(n=2000)
    kw = dict(obsNames=["x2", "y2"])
    with pytest.raises(ValueError):
        fu.PlotResiduals2D(m["model"], m["data"], residual="nonsense", **kw)
    with pytest.raises(ValueError):
        fu.PlotResiduals2D(m["model"], m["data"], oversample=0, **kw)
    with pytest.raises(ValueError):
        fu.PlotResiduals2D(m["model"], m["data"], range="not_a_range", **kw)


@pytest.mark.parametrize("verbose", [False, True])
def test_save_fit_results_roundtrips_through_results_to_dictionary(fu, tmp_path, verbose):
    # issue #28: the SaveFitResults table must be readable by the analysis tools
    m = build()
    res = fu.Fit(m["model"], m["data"], kSilent=True)
    fname = str(tmp_path / "fit.res")
    fu.SaveFitResults(res, fname, verbose=verbose)
    d = fu.resultsToDictionary(fname)
    for name in ("mean", "sig", "k", "ns", "nb"):
        par = m[name]
        assert d["variables"][name]["val"] == pytest.approx(par.getVal(), rel=1e-3)
        assert d["variables"][name]["err"] == pytest.approx(par.getError(), rel=1e-2)
    assert d["status"]["FitStatus"] == str(res.statusCodeHistory(0))
    assert d["status"]["CovQuality"] == str(res.covQual())
    assert fu.IsGoodFit(fname) == (res.status() == 0 and res.covQual() == 3)


def test_plot_fit_and_residuals_mpl_applies_style_to_its_figure_only(fu):
    # issue #33: the LHCb2 style must not leak into the global matplotlib state
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = build()
    res = fu.Fit(m["model"], m["data"], kSilent=True)
    frame = m["x"].frame()
    m["data"].plotOn(frame)
    m["model"].plotOn(frame)
    m["model"].plotOn(frame, fit.r.RooFit.Components("gs"))
    before = dict(plt.rcParams)
    fig, (ax1, ax2) = fu.plotFitAndResidualsMPL(frame)
    assert dict(plt.rcParams) == before
    assert fig is not None and ax2.get_ylim()[0] == 0
    plt.close(fig)
