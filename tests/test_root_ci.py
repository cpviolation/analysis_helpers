import os

import pytest

from analysis_helpers import is_root_available


@pytest.mark.skipif(
    os.environ.get("ANALYSIS_HELPERS_REQUIRE_ROOT") != "1",
    reason="only enforced in the CI job that provides ROOT",
)
def test_root_is_available_when_required():
    """In the ROOT CI job, ROOT-dependent tests must run, not be skipped."""
    assert is_root_available(), "ANALYSIS_HELPERS_REQUIRE_ROOT=1 but PyROOT cannot be imported"
