import os

import pytest

from hepbox import is_root_available


@pytest.mark.skipif(
    os.environ.get("HEPBOX_REQUIRE_ROOT") != "1",
    reason="only enforced in the CI job that provides ROOT",
)
def test_root_is_available_when_required():
    """In the ROOT CI job, ROOT-dependent tests must run, not be skipped."""
    assert is_root_available(), "HEPBOX_REQUIRE_ROOT=1 but PyROOT cannot be imported"


@pytest.mark.skipif(
    os.environ.get("HEPBOX_REQUIRE_ROOT") != "1",
    reason="only enforced in the CI job that provides ROOT",
)
def test_native_bindings_are_importable_when_required():
    """In the ROOT CI job the C++ extension must build and load (no silent skip)."""
    import hepbox

    assert hepbox.evaluate_threshold is not None, (
        "hepbox._cpp._core could not be imported although ROOT is available"
    )
    assert hepbox.evaluate_threshold_dacp is not None
