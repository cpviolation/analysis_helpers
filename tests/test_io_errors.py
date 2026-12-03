import threading
import time
import warnings

import numpy as np
import pandas as pd
import pytest
import uproot

from analysis_helpers import io


@pytest.fixture
def root_files(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"f{i}.root"
        with uproot.recreate(p) as f:
            f["t"] = {"x": np.arange(5.0) + 10 * i, "y": np.arange(5)}
        paths.append(str(p))
    return paths


def test_load_df_incremental_reads_real_files_in_order(root_files):
    for n in (1, 2):
        df = io.load_df_incremental(root_files, ["x"], "t", progress=False, n_workers=n)
        assert df["x"].tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24]


def test_unknown_branch_warns_and_names_it(root_files):
    with pytest.warns(RuntimeWarning, match="zzz"):
        io.load_df_incremental(root_files[:1], ["zzz"], "t", progress=False)


def test_wrong_tree_name_gives_specific_warning_and_empty_frame(root_files):
    with pytest.warns(RuntimeWarning) as rec:
        df = io.load_df_incremental(root_files, ["x"], "nope", progress=False)
    messages = [str(w.message) for w in rec]
    assert any("Tree 'nope' not found" in m for m in messages)
    assert any("No data could be loaded" in m for m in messages)
    assert df.empty and list(df.columns) == ["x"]


def test_branches_given_as_string(root_files):
    df = io.load_df_incremental(root_files[:1], "x", "t", progress=False)
    assert df["x"].tolist() == [0, 1, 2, 3, 4]
    with pytest.warns(RuntimeWarning):
        empty = io.load_df_incremental(root_files[:1], "x", "nope", progress=False)
    assert list(empty.columns) == ["x"]


def test_empty_tree_is_reported(tmp_path):
    p = tmp_path / "empty.root"
    with uproot.recreate(p) as f:
        f.mktree("t", {"x": "float64"})
    with pytest.warns(RuntimeWarning, match="no entries"):
        assert io._load_single_file_df(str(p), ["x"], "t", 100) is None


def test_get_concat_df_pandas_library(root_files):
    df = io.get_concat_df("t", root_files, branches=["x", "y"], library="pd")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 15
    assert io.get_concat_df("t", tuple(root_files), library="pd").shape[0] == 15


def test_parallel_loading_stops_when_generator_is_closed(monkeypatch):
    started = []
    lock = threading.Lock()

    def slow(path, branches, tree_name, chunk_size):
        with lock:
            started.append(path)
        time.sleep(0.05)
        return path, pd.DataFrame({"x": [1]})

    monkeypatch.setattr(io, "_load_single_file_df", slow)
    gen = io.iter_file_dfs([f"{i}.root" for i in range(40)], ["x"], "t",
                           progress=False, n_workers=2)
    next(gen)
    gen.close()
    assert len(started) < 40


def test_parallel_loading_preserves_order_with_uneven_durations(monkeypatch):
    def uneven(path, branches, tree_name, chunk_size):
        time.sleep(0.02 if path.startswith("0") else 0.0)
        return path, pd.DataFrame({"x": [int(path[0])]})

    monkeypatch.setattr(io, "_load_single_file_df", uneven)
    out = [p for p, _ in io.iter_file_dfs(["0.root", "1.root", "2.root", "3.root"],
                                          ["x"], "t", progress=False, n_workers=3)]
    assert out == ["0.root", "1.root", "2.root", "3.root"]


def test_reduce_data_files_validation_and_types():
    files = ["a", "b", "c"]
    assert io.reduce_data_files(tuple(files), 2, 1) == ("b", "c")
    assert io.reduce_data_files(files, np.int64(1), np.int64(2)) == ["c"]
    with pytest.raises(ValueError, match="greater than the number of files"):
        io.reduce_data_files(files, None, 5)
    with pytest.raises(ValueError, match="nstart"):
        io.reduce_data_files(files, 1, -1)
    with pytest.raises(ValueError, match="not an integer"):
        io.reduce_data_files(files, 1.5, 0)
    with pytest.warns(RuntimeWarning, match="Reducing"):
        assert io.reduce_data_files(files, 10, 1) == ["b", "c"]


def test_get_concat_df_branches_and_filter(root_files):
    arr = io.get_concat_df("t", root_files, branches=["x"])
    assert arr["x"].to_list()[:3] == [0.0, 1.0, 2.0]
    assert io.get_concat_df("t", root_files, filter="y").fields == ["y"]
    with pytest.raises(ValueError, match="either branches or filter"):
        io.get_concat_df("t", root_files, branches=["x"], filter="y")
    with pytest.raises(ValueError, match="library"):
        io.get_concat_df("t", root_files, library="bad")


@pytest.mark.skipif(not io._HAS_ROOT, reason="PyROOT not available")
def test_get_rdf_accepts_tuple_and_path_objects(root_files):
    from pathlib import Path

    rdf = io.get_rdf("t", tuple(Path(p) for p in root_files))
    assert rdf.Count().GetValue() == 15
    rdf = io.get_rdf("t", root_files, nfiles=1, nstart=1)
    assert rdf.Count().GetValue() == 5
