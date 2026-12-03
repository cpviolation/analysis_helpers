"""General-purpose plotting helpers (histograms, 2D arrays, graphs, layout).

Re-exported from :mod:`analysis_helpers.plotting`.
"""
import awkward as ak
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import numpy as np
import mplhep
import math
from .efficiency import binomial_error


def _format_bin_size(value, precision=12):
    """Return a compact decimal string for bin width labels.

    Avoid exposing floating-point artifacts such as 0.052000000000000005.
    """
    return f"{value:.{precision}f}".rstrip('0').rstrip('.')


def _get_fig_ax(ax=None):
    """Return ``(fig, ax)``, creating a new figure only if ``ax`` is None."""
    if ax is None:
        return plt.subplots()
    return ax.get_figure(), ax


def _as_numpy(data):
    """Convert awkward arrays to numpy; leave anything else untouched."""
    return ak.to_numpy(data) if isinstance(data, ak.Array) else data


def histogram_with_error(data, weights=None, **kwargs):
    """Compute histogram and error bars for a given data set.

    Args:
        data (array): the data to histogram
        weights (array, optional): weights for the data. Defaults to None.
        **kwargs: additional arguments for np.histogram.
            Supported extra key:
            - error_model (str): 'poisson' (default) or 'binomial'.

    Returns:
        tuple: histogram values and bin edges
    """
    bins = kwargs.get('bins', 100)
    range_ = kwargs.get('range', None)
    weights = kwargs.get('weights', weights)
    density = kwargs.get('density', False)
    error_model = kwargs.get('error_model', 'poisson')
    if error_model not in ['poisson', 'binomial']:
        raise ValueError("error_model must be 'poisson' or 'binomial'")

    # Always compute counts first and propagate their uncertainties.
    counts, edges = np.histogram(data, bins=bins, range=range_, weights=weights, density=False)

    if weights is not None:
        # Weighted uncertainty per bin: sqrt(sum w^2).
        sumw2, _ = np.histogram(data, bins=edges, weights=np.asarray(weights) ** 2, density=False)
        err_counts = np.sqrt(sumw2)
        norm = float(np.sum(weights))
    else:
        norm = float(np.sum(counts))
        # Unweighted uncertainty model.
        if error_model == 'binomial':
            if norm <= 0:
                err_counts = np.zeros_like(counts, dtype=float)
            else:
                # Each bin is a category of a multinomial sample.
                # Marginally, Var(N_i)=N p_i (1-p_i).
                probs = counts / norm
                err_counts = binomial_error(probs, norm)
        else:
            # Default: Poisson approximation per bin.
            err_counts = np.sqrt(counts)

    if not density:
        return (counts, edges), err_counts

    # For density=True, scale both histogram values and uncertainties by
    # the same normalization used for counts/(norm*bin_width).
    bin_widths = np.diff(edges)
    if norm == 0:
        hist_vals = np.zeros_like(counts, dtype=float)
        yerr = np.zeros_like(counts, dtype=float)
    else:
        scale = abs(norm) * bin_widths
        hist_vals = counts / scale
        yerr = err_counts / scale
    return (hist_vals, edges), yerr


def plot_hist(data, yerr=False, name=None, unit=None, ax=None, **kwargs):
    """Plot a histogram from an array

    Args:
        data (array): an array with the data to plot
        yerr (bool): if True, plot the y error bars
        name (str, optional): the variable name. Defaults to None.
        unit (str, optional): the unit name. Defaults to None.
        ax (axis, optional): matplotlib.axes object. Defaults to None.

    Returns:
        fig, ax: matplotlib figure and axis
    """
    # awkward to numpy if needed
    data_np_hist = type(data) is tuple and len(data) == 2
    if data_np_hist: # np.histogram
        dataA = data[0]
        #yerr = np.sqrt(dataA) if yerr else None
        # needs to add sumw2
    else:
        dataA = _as_numpy(data)
    # create figure if not existing
    fig, ax = _get_fig_ax(ax)
    # set default values
    if 'bins' not in kwargs or data_np_hist:
        kwargs['bins'] = len(data[1])-1 if data_np_hist else 100 
    if 'range' not in kwargs or data_np_hist:
        kwargs['range'] = (data[1][0],data[1][-1]) if data_np_hist else (np.nanmin(dataA), np.nanmax(dataA))
    # draw histogram
    hist, hist_err = histogram_with_error(dataA, **kwargs) if not data_np_hist else (data, None)
    mplhep.histplot(
        hist,
        yerr=hist_err if yerr else None,
        color=kwargs.get('color', 'black'),
        histtype=kwargs.get('histtype', 'step'),
        alpha=kwargs.get('alpha', None),
        label=kwargs.get('label', None),
        ax=ax,
    )
    # add labels
    bin_size = (kwargs['range'][1] - kwargs['range'][0]) / kwargs['bins']
    bin_size_label = _format_bin_size(bin_size)
    if unit is not None:
        ax.set_xlabel(f'{name} [{unit}]')
        ax.set_ylabel(f'Events / ({bin_size_label} {unit})')
    else:
        ax.set_xlabel(f'{name}')
        ax.set_ylabel(f'Events / ({bin_size_label})')
    # set x axis limits
    ax.set_xlim(kwargs['range'][0],kwargs['range'][1])
    return fig, ax


def plot_hists(data_arrays, yerrs=None, name=None, unit=None, ax=None, **kwargs):
    """Plot two histograms on the same axis using mplhep.histplot().

    Args:
        data_arrays (array<array>): Array with the data arrays for the each histogram.
        yerrs (list<bool>): for each data set if True, plot y error bars for the relevant histogram.
        name (str, optional): Name of the variable for the histograms. Defaults to None.
        unit (str, optional): Unit name for the histograms. Defaults to None.
        ax (axis, optional): Matplotlib axes object. Defaults to None.

    Returns:
        fig, ax: Matplotlib figure and axis.
    """
    dataA = [_as_numpy(data) for data in data_arrays]
    # Create figure and axes if not provided
    fig, ax = _get_fig_ax(ax)
    # Set default values for kwargs
    if 'bins' not in kwargs:
        kwargs['bins'] = 100
    if 'range' not in kwargs:
        min_val = min([np.nanmin(data) for data in dataA])
        max_val = max([np.nanmax(data) for data in dataA])
        kwargs['range'] = (min_val, max_val)
    if 'histtype' not in kwargs:
        kwargs['histtype'] = 'step'
    if 'color' not in kwargs:
        kwargs['color'] = None
    if 'alpha' not in kwargs:
        kwargs['alpha'] = None
    if 'weights' not in kwargs:
        kwargs['weights'] = None
    weights = kwargs.get('weights', None)
    kwargs.pop('weights')
    legends = kwargs.get('legend', None)
    den = kwargs.get('density', False)
    n_arrays = len(dataA)

    # Plot the histograms
    yerrs = [False] * n_arrays if yerrs is None else yerrs
    for i in range(n_arrays):
        hist, hist_err = histogram_with_error(dataA[i], weights=weights[i] if weights is not None else None, **kwargs)
        mplhep.histplot(hist, yerr=hist_err if yerrs[i] else None, histtype=kwargs['histtype'], alpha=kwargs['alpha'],
                        #color=kwargs['color'],
                          label=legends[i] if legends is not None else None, ax=ax)

    # Add labels
    bin_size = (kwargs['range'][1] - kwargs['range'][0]) / kwargs['bins']
    bin_size_label = _format_bin_size(bin_size)
    #print(kwargs['range'][1], kwargs['range'][0], kwargs['bins'], bin_size)
    if unit is not None:
        ax.set_xlabel(f'{name} [{unit}]')
        ax.set_ylabel(f'Events / ({bin_size_label} {unit})')
    else:
        ax.set_xlabel(f'{name}')
        ax.set_ylabel(f'Events / ({bin_size_label})')

    # Set x axis limits
    ax.set_xlim(kwargs['range'][0], kwargs['range'][1])

    # Add legend
    if legends is not None:
        ax.legend()

    return fig, ax


def plot_double_hist(data1, data2, yerr1=False, yerr2=False, name=None, unit=None, ax=None, **kwargs):
    """Plot two histograms on the same axis using mplhep.histplot().

    Args:
        data1 (array): Array with the data for the first histogram.
        data2 (array): Array with the data for the second histogram.
        yerr1 (bool): If True, plot y error bars for the first histogram.
        yerr2 (bool): If True, plot y error bars for the second histogram.
        name1 (str, optional): Name of the variable for the first histogram. Defaults to None.
        name2 (str, optional): Name of the variable for the second histogram. Defaults to None.
        unit1 (str, optional): Unit name for the first histogram. Defaults to None.
        unit2 (str, optional): Unit name for the second histogram. Defaults to None.
        ax (axis, optional): Matplotlib axes object. Defaults to None.

    Returns:
        fig, ax: Matplotlib figure and axis.
    """

    dataA = _as_numpy(data1)
    dataB = _as_numpy(data2)
    # Create figure and axes if not provided
    fig, ax = _get_fig_ax(ax)

    # Set default values for kwargs
    if 'bins' not in kwargs:
        kwargs['bins'] = 100
    if 'range' not in kwargs:
        min_val = min(np.nanmin(dataA), np.nanmin(dataB))
        max_val = max(np.nanmax(dataA), np.nanmax(dataB))
        kwargs['range'] = (min_val, max_val)
    if 'histtype' not in kwargs:
        kwargs['histtype'] = 'step'
    if 'color' not in kwargs:
        kwargs['color'] = 'black'
    wei1 = kwargs['weights1'] if 'weights1' in kwargs else None
    wei2 = kwargs['weights2'] if 'weights2' in kwargs else None
    leg1 = kwargs['legend1'] if 'legend1' in kwargs else None
    leg2 = kwargs['legend2'] if 'legend2' in kwargs else None
    den = kwargs['density'] if 'density' in kwargs else False
    # Compute histograms using np.histogram
    hist1 = np.histogram(dataA, bins=kwargs['bins'], range=kwargs['range'], weights=wei1, density=den)
    hist2 = np.histogram(dataB, bins=kwargs['bins'], range=kwargs['range'], weights=wei2, density=den)

    # Plot the first histogram
    mplhep.histplot(hist1, yerr=yerr1, histtype=kwargs['histtype'], color=kwargs['color'], label=leg1, ax=ax)

    # Plot the second histogram
    mplhep.histplot(hist2, yerr=yerr2, histtype=kwargs['histtype'], color='red', label=leg2, alpha=0.5, ax=ax)

    # Add labels
    bin_size = (kwargs['range'][1] - kwargs['range'][0]) / kwargs['bins']
    bin_size_label = _format_bin_size(bin_size)
    if unit is not None:
        ax.set_xlabel(f'{name} [{unit}]')
        ax.set_ylabel(f'Events / ({bin_size_label} {unit})')
    else:
        ax.set_xlabel(f'{name}')
        ax.set_ylabel(f'Events / ({bin_size_label})')

    # Set x axis limits
    ax.set_xlim(kwargs['range'][0], kwargs['range'][1])

    # Add legend (only if there is something to label)
    if leg1 is not None or leg2 is not None:
        ax.legend()

    return fig, ax


def plot_vertical_lines(ax, xline, color='red', linestyle='--'):
    """Plot vertical lines on an axis at specified values

    Args:
        ax (matplotlib.axes): axis object where to plot the lines
        xline (list): values of the x axis where to plot the lines
        color (str, optional): color of the lines. Defaults to 'red'.
        linestyle (str, optional): style of the line. Defaults to '--'.
    """
    for i in xline:
        ax.axvline(i, color=color, linestyle=linestyle)
    return


def plot_hist2d(x, y, ax=None, 
                xlabel=None, ylabel=None,
                vmax=None,
                **kwargs):
    """Plot and decorate a 2D histogram

    Args:
        x (array): the x values
        y (array): the y values
        ax (axis, optional): the axis where to plot the histogram. Defaults to None.
        xlabel (str, optional): x axis label. Defaults to None.
        ylabel (str, optional): y axis label. Defaults to None.
        vmax (float, optional): maximum value for the color scale. Defaults to None.

    Returns:
        fig, ax: figure and axis
    """    
    # create figure if not existing
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    # set default values
    bins = kwargs.get('bins', 100)
    if 'range' not in kwargs:
        kwargs['range'] = ( (np.min(x), np.max(x)), (np.min(y), np.max(y)) )
    wei = kwargs.get('weights', None)
    den = kwargs.get('density', False)
    hist2d = ax.hist2d(x, y, cmin=1, weights=wei, bins=bins, range=kwargs['range'], density=den, vmin=0, vmax=vmax)
    if xlabel is not None: ax.set_xlabel(xlabel)
    if ylabel is not None: ax.set_ylabel(ylabel)
    cbar = fig.colorbar(hist2d[3], ax=ax, label='Entries')
    # Set color bar ticks based on vmax if provided, otherwise use data maximum
    max_val = vmax if vmax is not None else np.max(hist2d[0][~np.isnan(hist2d[0])])
    cbar.set_ticks(np.linspace(0, max_val, 6))  # Set the color bar ticks
    try:
        fig.tight_layout()
        return fig, ax
    except Exception as e:
        warnings.warn(f"tight_layout() failed due to: {e}", RuntimeWarning)
        return fig, ax


def create_subplots(num_plots, figsize=(10, 6), scale_fonts=True):
    """Creates a figure and axes for a given number of plots

    For large grids the font size of the figure (ticks, and the title and axis
    labels of the created axes) is reduced to ``14 / (sqrt(num_plots) / 2)`` points when
    there are more than 4 plots.
    The global matplotlib ``rcParams`` are **not** modified. Titles and labels you
    set afterwards use the current global style; pass ``fontsize=`` to them to match.

    Args:
        num_plots (int): The total number of plots to create.
        figsize (tuple, optional): The size of the overall figure, specified as (width, height). Default is (10, 6).
        scale_fonts (bool, optional): Shrink the fonts of this figure for grids of more than 4 plots.
            Defaults to True. Use False to keep the current global font size.

    Returns:
        matplotlib.figure.Figure : The Matplotlib Figure object containing the subplots.
        list of matplotlib.axes._subplots.AxesSubplot : A flat list of Axes objects corresponding to the subplots. If the grid has more subplots than `num_plots`, unused axes are hidden.

    Example:

    .. code-block:: python

        >>> num_plots = 7
        >>> fig, axes = create_subplots(num_plots)
        >>> for i in range(num_plots):
        >>>     axes[i].plot([0, 1, 2], [i, i+1, i+2])
        >>>     axes[i].set_title(f"Plot {i+1}")
        >>> plt.tight_layout()
        >>> plt.show()

    """
    # Determine number of rows and columns
    cols = math.ceil(math.sqrt(num_plots))
    rows = math.ceil(num_plots / cols)
    # Create the figure and axes
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    # Flatten the axes array for easy iteration (even if it's 2D)
    axes = axes.flatten() if num_plots > 1 else [axes]
    font_scale = max(1, math.sqrt(num_plots) / 2)
    if scale_fonts and font_scale > 1:
        # Shrink the fonts of this figure only (base size 14, as before), no global state
        font_size = 14.0 / font_scale
        for ax in axes:
            ax.tick_params(labelsize=font_size)
            ax.title.set_fontsize(font_size)
            ax.xaxis.label.set_fontsize(font_size)
            ax.yaxis.label.set_fontsize(font_size)
    # Turn off unused axes
    for ax in axes[num_plots:]:
        ax.set_visible(False)
    return fig, axes


def plot_2darray(data, xbins=None, ybins=None, zrange=None,
                 xlabel='', ylabel='', colorbar_label='', 
                 title='', ax=None, lines=False):
    """Plots a 2D array as a heatmap

    Args:
        data (array): the data to plot
        xbins (array, optional): binning on the x axis. Defaults to None.
        ybins (array, optional): binning on the y axis. Defaults to None.
        zrange (tuple, optional): z-axis range as (min,max). Defaults to None.
        colorbar_label (str, optional): the color bar label. Defaults to ''.
        ax (axis, optional): the axis where to make the plot. Defaults to None.

    Returns:
        fig, axs: figure and axes
    """    
    # Creates a coordinates grid
    xbins = np.linspace(0, data.shape[0], data.shape[0]+1) if xbins is None else xbins
    ybins = np.linspace(0, data.shape[1], data.shape[1]+1) if ybins is None else ybins
    x_grid, y_grid = np.meshgrid(
        0.5 * (xbins[:-1] + xbins[1:]),
        0.5 * (ybins[:-1] + ybins[1:]),
        indexing='ij'
    )
    # Plot
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    # NaN entries (e.g. undefined asymmetry or efficiency) are left out of the colour
    # scale and drawn with the "bad" colour of the colormap (grey)
    data = np.asarray(data, dtype=float)
    zrange = (np.nanmin(data), np.nanmax(data)) if zrange is None else zrange
    vmin, vmax = zrange  # Set the desired color range
    cmap = plt.get_cmap('viridis').with_extremes(bad='lightgrey')
    c = ax.pcolormesh(x_grid, y_grid, np.ma.masked_invalid(data).T,
                      shading='auto', cmap=cmap,
                      vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(c, ax=ax, label=colorbar_label)
    cbar.set_ticks(np.linspace(vmin, vmax, 6))  # Set the color bar ticks
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    # Add grid lines if specified
    if lines:
        for x in xbins:
            ax.axvline(x=x, color='k', linestyle='--', linewidth=1)
        for y in ybins:
            ax.axhline(y=y, color='k', linestyle='--', linewidth=1)
    try:
        fig.tight_layout()
        return fig, ax
    except Exception as e:
        warnings.warn(f"tight_layout() failed due to: {e}", RuntimeWarning)
        return fig, ax


def plot_graph(x, y, xerr=None, yerr=None, xlabel='', ylabel='', title='', ax=None, **kwargs):
    """Plots a graph with x and y values

    Args:
        x (array): x values
        y (array): y values
        xerr (array, optional): x error values. Defaults to None.
        yerr (array, optional): y error values. Defaults to None.
        xlabel (str, optional): x axis label. Defaults to ''.
        ylabel (str, optional): y axis label. Defaults to ''.
        title (str, optional): plot title. Defaults to ''.
        ax (axis, optional): the axis where to make the plot. Defaults to None.

    Returns:
        fig, ax: figure and axes
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    if xerr is not None or yerr is not None:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, **kwargs)
    else:
        ax.plot(x, y, **kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    try:
        fig.tight_layout()
        return fig, ax
    except Exception as e:
        warnings.warn(f"tight_layout() failed due to: {e}", RuntimeWarning)
        return fig, ax


def configure_plot_layout(fig, method='tight_layout'):
    """Configure plot layout to prevent text overlapping.

    Args:
        fig (matplotlib.figure.Figure): The matplotlib figure.
        method (str): Layout method ('tight_layout', 'constrained', 'subplots_adjust').
    """
    if method == 'constrained':
        # Use constrained layout (newer matplotlib feature)
        fig.set_constrained_layout(True)
    elif method == 'subplots_adjust':
        # Manual adjustment of subplot parameters
        fig.subplots_adjust(
            left=0.1,    # left margin
            bottom=0.15, # bottom margin
            right=0.95,  # right margin
            top=0.9,     # top margin
            wspace=0.4,  # width spacing between subplots
            hspace=0.5   # height spacing between subplots
        )
    else:  # default: tight_layout
        plt.tight_layout(pad=1.5, h_pad=2.0, w_pad=1.5)


def create_fit_figure_grid(nrows=4, ncols=2, figsize=(20,34)):
    """
    Create a figure with a grid of subplots, each containing two axes
    suitable for plotFitAndResidualsMPL output.

    Args:
        nrows (int): Number of rows in the grid.
        ncols (int): Number of columns in the grid.
        figsize (tuple): Size of the figure (width, height).
    
    Returns:
        fig: matplotlib figure
        axes_pairs: list of (ax1, ax2) tuples for each subplot
    """
    fig = plt.figure(figsize=figsize)
    main_gs = fig.add_gridspec(nrows, ncols, hspace=0.3, wspace=0.3, top=0.95)

    axes_pairs = []
    for row in range(nrows):
        for col in range(ncols):
            nested_gs = gridspec.GridSpecFromSubplotSpec(
                2, 1, main_gs[row, col], 
                height_ratios=[1, 3], 
                hspace=0.1
            )
            ax1 = fig.add_subplot(nested_gs[0, 0])  # Residuals
            ax2 = fig.add_subplot(nested_gs[1, 0], sharex=ax1)  # Fit
            axes_pairs.append((ax1, ax2))

    return fig, axes_pairs


def hide_unused_axes(ax_grid, used_slots):
    """Hide subplot slots that were not used for plotting.

    Args:
        ax_grid (array-like): 2D array of axes objects.
        used_slots (set of tuples): Set of (row, col) indices indicating which axes were used for plotting. Unused axes will be hidden.

    Returns:
        None: The function modifies the visibility of axes in place.
    """
    ax_array = np.asarray(ax_grid)
    if ax_array.ndim == 1:
        # Keep behavior robust for single-row/single-column layouts.
        ax_array = ax_array.reshape(1, -1)
    for y in range(ax_array.shape[0]):
        for x in range(ax_array.shape[1]):
            if (y, x) not in used_slots:
                ax_array[y, x].set_visible(False)
