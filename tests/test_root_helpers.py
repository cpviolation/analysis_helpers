import numpy as np
import pytest
import numpy as np

from analysis_helpers import root_helpers


def test_ttree2array_reads_tree_defined_with_definetree():
    if not root_helpers.is_root_available():
        pytest.skip("PyROOT not available")

    # values go through the buffers returned in "vars" (the branches point to them);
    # assigning attributes on the tree does not write into them
    defined = root_helpers.DefineTree({"w_nsig": "F", "w_nbkg": "F"}, "ntp_sweights", "tree with s-weights")
    tree, buffers = defined['tree'], defined['vars']
    for val1, val2 in [(0.5, 1.5), (1.25, -0.25)]:
        buffers['w_nsig'][0] = val1
        buffers['w_nbkg'][0] = val2
        tree.Fill()

    arr = root_helpers.TTree2Array(tree)
    assert arr.shape == (2, 2)
    assert np.allclose(arr[:, 0], [0.5, 1.25])
    assert np.allclose(arr[:, 1], [1.5, -0.25])


def test_is_root_available_returns_boolean():
    assert isinstance(root_helpers.is_root_available(), bool)


def test_require_root_matches_environment():
    if root_helpers.is_root_available():
        root_helpers.require_root()
    else:
        with pytest.raises(ImportError, match="PyROOT is not available"):
            root_helpers.require_root()


def test_root_backed_function_fails_cleanly_without_root():
    if root_helpers.is_root_available():
        pytest.skip("PyROOT is available; optional-ROOT fallback path is not active")

    with pytest.raises(ImportError, match="PyROOT is not available"):
        root_helpers.DefineTree({"x": "F"})


def test_ttree2array_handles_in_memory_tree(monkeypatch):
    if not root_helpers.is_root_available():
        pytest.skip("PyROOT is not available; in-memory ROOT fallback cannot be exercised")

    class FakeLeaf:
        def __init__(self, name):
            self._name = name

        def GetName(self):
            return self._name

    class FakeTree:
        def __init__(self, rows):
            self._rows = rows

        def GetListOfLeaves(self):
            return [FakeLeaf("a"), FakeLeaf("b")]

        def GetEntries(self):
            return len(self._rows)

        def GetCurrentFile(self):
            return None

        def GetEntry(self, entry_idx):
            self.a, self.b = self._rows[entry_idx]
            return 1

    class FailIfUsed:
        def EnableImplicitMT(self):
            raise AssertionError("RDataFrame path should not be used for in-memory trees")

        def RDataFrame(self, *_args, **_kwargs):
            raise AssertionError("RDataFrame path should not be used for in-memory trees")

    monkeypatch.setattr(root_helpers, "r", FailIfUsed())

    arr = root_helpers.TTree2Array(FakeTree([(1.0, 2.0), (3.0, 4.0)]))

    assert arr.shape == (2, 2)
    assert np.allclose(arr, np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_root2mpltext_keeps_plain_text_unchanged():
    assert root_helpers.ROOT2MPLText("Mass [MeV]") == "Mass [MeV]"


def test_root2mpltext_converts_root_math_syntax():
    label = "#Delta m = m(D^{*+}) - m(D^{0})"
    converted = root_helpers.ROOT2MPLText(label)
    assert converted == "$\\Delta m = m(D^{*+}) - m(D^{0})$"


def test_root2mpltext_converts_root_text_styles():
    label = "#it{Signal} #bf{Yield}"
    converted = root_helpers.ROOT2MPLText(label)
    assert converted == "$\\mathit{Signal} \\mathbf{Yield}$"


def test_root2mpltext_keeps_plain_words_outside_math():
    assert root_helpers.ROOT2MPLText("B^{0} signal") == "$B^{0}$ signal"
    assert root_helpers.ROOT2MPLText("m_{K#pi} [MeV]") == "$m_{K\\pi}$ [MeV]"
    assert root_helpers.ROOT2MPLText("N_{sig} events in bin") == "$N_{sig}$ events in bin"


def test_root2mpltext_bare_underscore_is_not_math():
    assert root_helpers.ROOT2MPLText("my_var") == "my_var"
    assert root_helpers.ROOT2MPLText("my_var and #mu") == "my_var and $\\mu$"


def test_root2mpltext_strips_unsupported_commands():
    assert root_helpers.ROOT2MPLText("#color[2]{x}") == "${x}$"
    assert "splitline" not in root_helpers.ROOT2MPLText("#splitline{a}{b}")
    assert root_helpers.ROOT2MPLText("#font[42]{N}") == "${N}$"


def test_root2mpltext_output_is_parseable_by_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["#Delta m [MeV]", "B^{0} signal", "#splitline{a}{b}", "#color[2]{x} #pm #sqrt{2}",
              "#frac{#alpha}{#beta} events", "#bar{p}#it{p} #rightarrow #mu^{+}#mu^{-}", "50% of #pi^{0}"]
    fig = plt.figure()
    for label in labels:
        fig.text(0.5, 0.5, root_helpers.ROOT2MPLText(label))
    fig.canvas.draw()  # raises ValueError on an unparseable mathtext string
    plt.close(fig)
