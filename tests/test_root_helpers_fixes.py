import os
from array import array

import numpy as np
import pytest
import uproot

from analysis_helpers import _root_import, root_helpers as rh

needs_root = pytest.mark.skipif(not rh.is_root_available(), reason="PyROOT not available")


# ---- no ROOT needed -------------------------------------------------------

def test_missing_root_proxy_behaves_for_introspection_and_still_raises_for_use():
    class FakeBroken:  # mimic what import_root_with_proxy builds when ROOT is missing
        pass

    # build the proxy through the public function with ROOT forced to be unimportable
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "ROOT":
            raise ModuleNotFoundError("No module named 'ROOT'", name="ROOT")
        return real_import(name, *a, **k)

    builtins.__import__ = fake_import
    try:
        proxy, has_root = _root_import.import_root_with_proxy("custom message")
    finally:
        builtins.__import__ = real_import
    assert has_root is False
    assert hasattr(proxy, "__wrapped__") is False  # dunder lookup: AttributeError, not ImportError
    with pytest.raises(ImportError, match="custom message"):
        proxy.TFile


def test_broken_root_install_warns_but_keeps_package_importable():
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "ROOT":
            raise ImportError("libCore.so: cannot open shared object file")
        return real_import(name, *a, **k)

    builtins.__import__ = fake_import
    try:
        with pytest.warns(RuntimeWarning, match="could not be imported"):
            proxy, has_root = _root_import.import_root_with_proxy()
    finally:
        builtins.__import__ = real_import
    assert has_root is False


def test_save_and_load_np_histograms_roundtrip_without_root(tmp_path):
    path = str(tmp_path / "h.root")
    hists = {
        "h1": (np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0, 3.0])),
        "h2": (np.array([4.0, 5.0]), np.array([0.0, 1.0, 2.0])),
    }
    rh.save_np_histograms_uproot(hists, path)
    out = rh.load_np_histograms_uproot(path)
    assert set(out) == {"h1", "h2"}
    assert np.allclose(out["h1"][0], hists["h1"][0])
    assert np.allclose(out["h2"][1], hists["h2"][1])


def test_load_np_histograms_skips_non_histogram_objects(tmp_path):
    path = str(tmp_path / "mixed.root")
    with uproot.recreate(path) as f:
        f["h"] = (np.array([1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        f["t"] = {"x": np.arange(3.0)}
    out = rh.load_np_histograms_uproot(path)
    assert set(out) == {"h"}


# ---- ROOT needed ----------------------------------------------------------

@needs_root
def test_define_tree_types_including_char_and_bool():
    r = rh.r
    made = {tc: rh.DefineTree({"x": tc}, name=f"t_{tc}") for tc in ("I", "F", "D", "L", "O", "C")}
    titles = {tc: str(d["tree"].GetBranch("x").GetTitle()) for tc, d in made.items()}
    assert titles == {tc: f"x/{tc}" for tc in made}
    t = made["I"]["tree"]
    made["I"]["vars"]["x"][0] = 7
    t.Fill()
    assert t.GetEntries() == 1


@needs_root
def test_save_cans_as_pdf_single_and_multiple_and_suffix(tmp_path):
    r = rh.r
    r.gROOT.SetBatch(True)
    c1 = rh.Canvas("c_a")["canvas"]
    c2 = rh.Canvas("c_b")["canvas"]
    one = str(tmp_path / "one")
    rh.SaveCansAsPdf(one, [c1])
    assert open(one + ".pdf", "rb").read().rstrip().endswith(b"%%EOF")
    two = str(tmp_path / "two.pdf")  # suffix already present
    rh.SaveCansAsPdf(two, [c1, c2])
    assert os.path.exists(two) and not os.path.exists(two + ".pdf")
    assert open(two, "rb").read().rstrip().endswith(b"%%EOF")
    rh.SaveCansAsPdf(str(tmp_path / "none"), [])  # no canvases: nothing to do


@needs_root
def test_load_compiled_libraries_raises_for_missing_library():
    with pytest.raises(OSError, match="Could not load"):
        rh.LoadCompiledLibraries(["/no/such/library.so"])
    rh.LoadCompiledLibraries(None)


def _small_tree():
    r = rh.r
    tree = r.TTree("tt", "tt")
    x = array("d", [0.0])
    y = array("i", [0])
    tree.Branch("x", x, "x/D")
    tree.Branch("y", y, "y/I")
    for i in range(5):
        x[0] = 1.5 * i
        y[0] = i
        tree.Fill()
    return tree, x, y


@needs_root
def test_ttree2array_values_unknown_leaf_and_threading_state_restored():
    r = rh.r
    if r.IsImplicitMTEnabled():
        r.DisableImplicitMT()
    tree, _x, _y = _small_tree()
    arr = rh.TTree2Array(tree)
    assert arr.shape == (5, 2)
    assert np.allclose(arr[:, 0], 1.5 * np.arange(5))
    assert not r.IsImplicitMTEnabled()
    with pytest.raises(ValueError, match="nope"):
        rh.TTree2Array(tree, ["x", "nope"])
    assert not r.IsImplicitMTEnabled()


@needs_root
def test_ttree2array_keeps_threading_if_it_was_enabled():
    r = rh.r
    r.EnableImplicitMT()
    try:
        tree, _x, _y = _small_tree()
        rh.TTree2Array(tree)
        assert r.IsImplicitMTEnabled()
    finally:
        r.DisableImplicitMT()


@needs_root
def test_root2mplcolor_known_and_unknown_colours():
    r = rh.r
    assert rh.ROOT2MPLColor(r.gROOT.GetColor(r.kBlue)) == "tab:blue"
    assert rh.ROOT2MPLColor(r.gROOT.GetColor(r.kRed)) == "tab:red"
    assert rh.ROOT2MPLColor(r.gROOT.GetColor(r.kGreen)) == "tab:green"
    # previously silently 'tab:blue'
    assert rh.ROOT2MPLColor(r.gROOT.GetColor(r.kBlack)) == "#000000"
    yellow = rh.ROOT2MPLColor(r.gROOT.GetColor(r.kYellow))
    assert yellow.startswith("#") and yellow != "#1f77b4"
