import os
import warnings

import numpy as np
import pytest

from analysis_helpers.dalitz import DalitzKinematics
from analysis_helpers.phasespace import (
    CombinedPhaseSpace,
    DalitzPhaseSpace,
    DecayTimePhaseSpace,
)
from analysis_helpers.utils import run_command, temporary_file_name


def test_run_command_string_and_list():
    assert run_command("echo hello").stdout.strip() == "hello"
    assert run_command(["echo", "a b"]).stdout.strip() == "a b"
    # list form is not interpreted by a shell
    assert run_command(["echo", "$HOME"]).stdout.strip() == "$HOME"


def test_temporary_file_name_is_removed():
    with temporary_file_name() as name:
        assert os.path.exists(name)
    assert not os.path.exists(name)


def test_rng_makes_samples_reproducible_and_default_still_global():
    dps = DalitzPhaseSpace(0.14, 0.14, 0.14, 1.865)
    a = dps.uniform_sample(500, rng=np.random.default_rng(3))
    b = dps.uniform_sample(500, rng=np.random.default_rng(3))
    assert np.array_equal(a, b)
    np.random.seed(5)
    c = dps.uniform_sample(500)
    np.random.seed(5)
    d = dps.uniform_sample(500)
    assert np.array_equal(c, d)


def test_decaytime_and_combined_accept_rng():
    dt = DecayTimePhaseSpace(tau=0.41, tmin=0.0, tmax=5.0)
    x = dt.unfiltered_sample(100, rng=np.random.default_rng(1))
    y = dt.unfiltered_sample(100, rng=np.random.default_rng(1))
    assert np.array_equal(x, y)
    comb = CombinedPhaseSpace(DalitzPhaseSpace(0.14, 0.14, 0.14, 1.865), dt)
    s1 = comb.unfiltered_sample(50, rng=np.random.default_rng(2))
    s2 = comb.unfiltered_sample(50, rng=np.random.default_rng(2))
    assert np.array_equal(s1, s2)


def test_dalitz_kinematics_snake_case_aliases():
    k = DalitzKinematics(1.865, [0.14, 0.14, 0.49])
    assert k.m_sq_min([0, 1]) == k.mSqMin([0, 1])
    assert k.m_sq_max([0, 1]) == k.mSqMax([0, 1])
    assert k.other_daughter([0, 1]) == k.otherDaughter([0, 1]) == 2
    assert np.allclose(k.e_star2(1.0, [0, 1]), k.EStar2(1.0, [0, 1]))
    assert np.allclose(k.e_star3(1.0, [0, 1]), k.EStar3(1.0, [0, 1]))
    assert k.other_mass_sq(1.0, 1.0) == k.OtherMassSq(1.0, 1.0)
    for a, b in zip(k.contour([0, 1], 10), k.Contour([0, 1], 10)):
        assert np.allclose(a, b)


def test_unreadable_root_file_warns_and_is_skipped(tmp_path):
    from analysis_helpers.io import _load_single_file_df

    bad = tmp_path / "not_a_root_file.root"
    bad.write_text("garbage")
    with pytest.warns(RuntimeWarning, match="unreadable"):
        assert _load_single_file_df(str(bad), ["x"], "tree", 100) is None
