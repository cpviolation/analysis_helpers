from ._root_import import import_root_with_proxy
r, _HAS_ROOT = import_root_with_proxy()
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import Iterable, Iterator
from tqdm import tqdm
import uproot
import pandas as pd
import os
import warnings
from pathlib import Path
from .root_helpers import require_root
from .utils import remove_newlines
import yaml


def load_data(filename):
    """Load data from a file

    Args:
        filename (str): the name of the file to load

    Returns:
        list: the data from the file
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f'File not found: {filename}')
    with open(filename, 'r') as f:
        data = f.read().splitlines()
    return data


def _as_branch_list(branches):
    """Normalise ``branches`` (None, a single name or an iterable of names) to a list or None."""
    if branches is None:
        return None
    if isinstance(branches, str):
        return [branches]
    return list(branches)


def _load_single_file_df(path, branches, tree_name, chunk_size) -> tuple[str, pd.DataFrame] | None:
    """Read one ROOT file into a dataframe.

    Returns:
        tuple[str, pandas.DataFrame] | None: ``(path, dataframe)`` when data
        is read successfully, otherwise ``None``.
    """
    try:
        with uproot.open(path) as f:
            tree = f[tree_name]
            parts = []
            for part in tree.iterate(branches, library='pd', step_size=chunk_size):
                parts.append(part)
            if parts:
                df = pd.concat(parts, ignore_index=True)
                # uproot silently returns no columns for unknown branch names
                missing = [b for b in _as_branch_list(branches) or []
                           if isinstance(b, str) and b not in df.columns]
                if missing:
                    warnings.warn(f"Branches {missing} not found in tree '{tree_name}' of {path}",
                                  RuntimeWarning)
                return path, df
            warnings.warn(f"Tree '{tree_name}' in {path} has no entries; file skipped", RuntimeWarning)
            return None
    except KeyError as exc:
        warnings.warn(f"Tree '{tree_name}' not found in {path} ({exc}); file skipped", RuntimeWarning)
        return None
    except Exception as exc:
        # skip unreadable files, but tell the user
        warnings.warn(f"Skipping unreadable file {path}: {exc}", RuntimeWarning)
        return None
    return None


def iter_file_dfs(
    paths: Iterable[str],
    branches,
    tree_name,
    chunk_size=100_000,
    progress=True,
    n_workers=1,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield one DataFrame per ROOT file.

    The function opens each file with uproot, iterates a tree in chunks,
    and concatenates chunks from the same file into a single DataFrame.
    Files that cannot be opened/read are skipped.

    Args:
        paths: Iterable of ROOT file paths.
        branches: Branch names to read from the tree.
        tree_name: Name of the TTree inside each file.
        chunk_size: Number of entries per chunk while iterating.
        progress: If True, wrap file iteration with a tqdm progress bar.
        n_workers: Number of worker threads used to load files. Use ``1`` for
            sequential loading.

    Yields:
        tuple[str, pandas.DataFrame]: Pair ``(path, dataframe)`` for each
        readable file containing at least one chunk.
    """
    if n_workers < 1:
        raise ValueError('n_workers must be >= 1')

    if n_workers == 1:
        iterator = tqdm(paths, desc='Loading files') if progress else paths
        for p in iterator:
            result = _load_single_file_df(p, branches, tree_name, chunk_size)
            if result is not None:
                yield result
        return

    # Bounded sliding window of futures: results are yielded in input order,
    # memory stays bounded and abandoning the generator stops further reads.
    total = len(paths) if hasattr(paths, '__len__') else None
    bar = tqdm(total=total, desc='Loading files') if progress else None
    path_iter = iter(paths)
    pending = deque()
    executor = ThreadPoolExecutor(max_workers=n_workers)

    def submit_next():
        try:
            p = next(path_iter)
        except StopIteration:
            return False
        pending.append(executor.submit(_load_single_file_df, p, branches, tree_name, chunk_size))
        return True

    try:
        for _ in range(2 * n_workers):
            if not submit_next():
                break
        while pending:
            result = pending.popleft().result()
            submit_next()
            if bar is not None:
                bar.update(1)
            if result is not None:
                yield result
    finally:
        for fut in pending:
            fut.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        if bar is not None:
            bar.close()


def get_concat_df(name, data_files,
               branches=None, filter=None, 
               nfiles=None, nstart=0, library=None):
    """Get a concatenation of tuples from data files

    Args:
        name (str): the tuples name
        data_files (list): list of data files.
        branches (list, optional): the list of branches to load. Defaults to None.
        filter (str, optional): the filter to apply. Defaults to None.
        nfiles (int, optional): the number of files to load. Defaults to None.
        nstart (int, optional): the index of the file to start the list with. Defaults to 0.
        library (str, optional): the library to convert the data to. Defaults to None.

    Raises:
        ValueError: if data_files is not a list/tuple, library is invalid, or both
            branches and filter are given

    Returns:
        array: An array with all or the specified variables
    """
    if not isinstance(data_files, (list, tuple)):
        raise ValueError('Invalid data (not a list)')
    if library not in [None, 'pd', 'np']:
        raise ValueError(f'Invalid library: {library} (must be in [None, "pd", "np"])')
    data_files = reduce_data_files(data_files, nfiles, nstart)
    # Only forward the selection arguments that were given: passing
    # ``filter_name=None`` together with ``expressions`` makes uproot raise.
    if branches is not None and filter is not None:
        raise ValueError('Pass either branches or filter, not both')
    selection = {}
    if branches is not None:
        selection['expressions'] = branches
    if filter is not None:
        selection['filter_name'] = filter
    files = [f"{fname}:{name}" for fname in data_files]
    if library == 'pd':
        # let uproot build the DataFrame directly
        return uproot.concatenate(files, step_size='200 MB', library='pd', **selection)
    df = uproot.concatenate(files, step_size='200 MB', **selection)
    if library == 'np':
        # Convert to numpy array
        np_df = df.to_numpy()
        return np_df
    return df
    

def load_df_incremental(
    paths,
    branches,
    tree_name,
    chunk_size=100_000,
    progress=True,
    n_workers=1,
):
    """Load and concatenate data from multiple ROOT files.

    This function consumes :func:`iter_file_dfs` and performs one final
    concatenation across files.

    Args:
        paths: Iterable of ROOT file paths.
        branches: Branch names to read from each tree.
        tree_name: Name of the TTree inside each file.
        chunk_size: Number of entries per chunk while iterating.
        progress: If True, show a file-level progress bar.
        n_workers: Number of worker threads used to load files. Use ``1`` for
            sequential loading.

    Returns:
        pandas.DataFrame: Concatenated dataframe for all readable files.
        If no data is read, returns an empty dataframe with ``branches`` as
        columns.
    """
    # Efficient final concatenation, while still processing one file at a time
    all_parts = []
    for _, file_df in iter_file_dfs(
        paths,
        branches,
        tree_name,
        chunk_size=chunk_size,
        progress=progress,
        n_workers=n_workers,
    ):
        all_parts.append(file_df)
    if all_parts:
        return pd.concat(all_parts, ignore_index=True)
    warnings.warn("No data could be loaded from any input file; returning an empty DataFrame",
                  RuntimeWarning)
    return pd.DataFrame(columns=_as_branch_list(branches))


def cache_is_valid(paths, cache_path):
    """Check whether a cache file is up to date with respect to inputs.

    The cache is considered valid when it exists and no readable input file has
    a modification time newer than the cache file.

    Missing input files are ignored, while other stat/mtime failures force the
    cache to be considered invalid.

    Args:
        paths: Iterable of input file paths.
        cache_path: Path to the cache file.

    Returns:
        bool: True if cache can be reused, False if it should be rebuilt.
    """
    cp = Path(cache_path)
    if not cp.exists():
        return False
    try:
        cache_mtime = cp.stat().st_mtime
    except OSError:
        return False
    for p in paths:
        try:
            if os.path.getmtime(p) > cache_mtime:
                return False
        except FileNotFoundError:
            # if a file is missing, ignore it for cache validation
            continue
        except OSError:
            # if mtime fails for any file, fall back to rebuild
            return False
    return True


def reduce_data_files(data_files, nfiles=None, nstart=None):
    """Given a lis of data files, reduce the list to a subset

    Args:
        data_files (list): the list of data files.
        nfiles (int, optional): the number of files to keep. Defaults to None.
        nstart (int, optional): the number of files to skip. Defaults to None.

    Returns:
        list: the subset of data files
    """
    if not isinstance(data_files, (list, tuple)):
        raise ValueError('Invalid data (not a list)')
    if nstart is not None and (not isinstance(nstart, Integral) or isinstance(nstart, bool)):
        raise ValueError(f'Invalid nstart: {nstart} (not an integer)')
    if nfiles is not None and (not isinstance(nfiles, Integral) or isinstance(nfiles, bool)):
        raise ValueError(f'Invalid nfiles: {nfiles} (not an integer)')
    if nstart is None:
        nstart = 0
    if nstart < 0:
        raise ValueError(f'Invalid parameters: nstart={nstart} (must be positive)')
    if nstart > len(data_files):
        raise ValueError(f'Invalid parameters: {nstart} (greater than the number of files)')
    if nfiles is None:
        nfiles = len(data_files)-nstart
    if nfiles < 0:
        raise ValueError(f'Invalid parameters: nfiles={nfiles} (must be positive)')
    if nfiles > len(data_files)-nstart:
        warnings.warn(f'Invalid parameters: {nfiles} (greater than the number of files). Reducing to {len(data_files)-nstart}',
                      RuntimeWarning)
        nfiles = len(data_files)-nstart
    return data_files[nstart:nstart+nfiles]


def get_rdf(name, data,
            nfiles=None, nstart=0, daskclient=None, verbose=False):
    """Gets a `ROOT.TChain` from data files

    Args:
        name (str): the tuple name.
        data (list): list of data files.
        nfiles (int, optional): the number of files to load. Defaults to None.
        nstart (int, optional): the index of the file to start the list with. Defaults to 0.
        daskclient (dask.distributed.Client, optional): the dask client to use. Defaults to None.

    Raises:
        ValueError: Invalid data type for source
        ValueError: Invalid list for data type in source

    Returns:
        ROOT.RDataFrame: A `ROOT.RDataFrame` with all the data
    """
    if not isinstance(data, (list, tuple)):
        raise ValueError('Invalid data (not a list)')
    require_root()
    data_files = reduce_data_files(data, nfiles, nstart)
    if verbose: 
        print(data_files)
    data_files = [os.fspath(p) for p in data_files]
    rdf = r.RDataFrame(name, data_files) if daskclient is None  else \
          r.RDF.Experimental.Distributed.Dask.RDataFrame(name, data_files, daskclient=daskclient)
    return rdf


def load_selection_options(filename):
    """Load selection options from a YAML file

    Args:
        filename (str): the name of the file to load

    Returns:
        dict: the selection options
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f'File not found: {filename}')
    with open(filename, 'r') as f:
        options = remove_newlines(yaml.safe_load(f))
    return options