import awkward as ak
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import numpy as np
import mplhep
import math
from .kinematics import estar2, estar3
from .efficiency import get_efficiency, get_efficiency_array
from .asymmetry import get_asymmetry_array
from .efficiency import binomial_error
from matplotlib.colors import LogNorm
# mplhep.style.use("LHCb2")


def _format_bin_size(value, precision=12):
    """Return a compact decimal string for bin width labels.

    Avoid exposing floating-point artifacts such as 0.052000000000000005.
    """
    return f"{value:.{precision}f}".rstrip('0').rstrip('.')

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
    elif data is ak.highlevel.Array:
        dataA = data.to_numpy()
    else:
        dataA = data
    # create figure if not existing
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    # set default values
    if 'bins' not in kwargs or data_np_hist:
        kwargs['bins'] = len(data[1])-1 if data_np_hist else 100 
    if 'range' not in kwargs or data_np_hist:
        kwargs['range'] = (data[1][0],data[1][-1]) if data_np_hist else (min(data), max(data))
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
    return ax if fig is None else fig, ax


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
    dataA = [data.to_numpy() if data is ak.highlevel.Array else data for data in data_arrays]
    # Create figure and axes if not provided
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    # Set default values for kwargs
    if 'bins' not in kwargs:
        kwargs['bins'] = 100
    if 'range' not in kwargs:
        min_val = min([min(data) for data in data_arrays])
        max_val = max([max(data) for data in data_arrays])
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
    # Compute histograms using np.histogram
    n_arrays = len(dataA)
    hists = [np.histogram(dataA[i], bins=kwargs['bins'], range=kwargs['range'], 
                          weights=None if weights is None else weights[i], 
                          density=den) for i in range(n_arrays)]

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

    return ax if fig is None else fig, ax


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

    dataA = data1.to_numpy() if data1 is ak.highlevel.Array else data1
    dataB = data2.to_numpy() if data2 is ak.highlevel.Array else data2
    # Create figure and axes if not provided
    fig = None
    if ax is None:
        fig, ax = plt.subplots()

    # Set default values for kwargs
    if 'bins' not in kwargs:
        kwargs['bins'] = 100
    if 'range' not in kwargs:
        min_val = min(min(data1), min(data2))
        max_val = max(max(data1), max(data2))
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
    mplhep.histplot(hist1, yerr=yerr1, histtype=kwargs['histtype'], color=kwargs['color'], label=leg1)

    # Plot the second histogram
    mplhep.histplot(hist2, yerr=yerr2, histtype=kwargs['histtype'], color='red', label=leg2, alpha=0.5)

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

    # Add legend
    ax.legend()

    return ax if fig is None else fig, ax


def plot_significance_and_purity(metrics, values, sel_name=None, axs=None, **kwargs):
    """Plots the significance and purity of a selection

    Args:
        metrics (dict): a dictionary with significance and purity values
        values (array): array of the selections
        sel_name (str, optional): the name of the selection. Defaults to None.

    Returns:
        fig, axs, ax2: matplotlib figure and axes
    """
    fig = None
    if axs is None:   
        fig, axs = plt.subplots(2, 2, figsize=[12, 7], 
                               gridspec_kw={'height_ratios': [0.1, 1], 'hspace': 0.3, 'wspace': 0.4})
        # Create legend axis (top row, spanning both columns)
        ax_legend = plt.subplot2grid((2, 2), (0, 0), colspan=2, fig=fig)
        ax_legend.axis('off')  # Hide the legend axis
        ax_legend.set_xticks([])  # Remove x-axis ticks
        ax_legend.set_yticks([])  # Remove y-axis ticks
        # Use the bottom row for the actual plots
        axs[0, 0].set_visible(False)  # Hide the unused top-left subplot
        axs[0, 1].set_visible(False)  # Hide the unused top-left subplot
        axs = axs[1]  # Use only the bottom row axes

    
    # unpack the metrics
    significance = np.array([k['significance'] for k in metrics])
    purity = np.array([k['purity'] for k in metrics])
    significance_purity = np.array([k['significance_purity'] for k in metrics])
    
    # Define colors for the three series
    colors = ['blue', 'red', 'green']
    
    # plot with specific colors
    line_s = axs[1].errorbar(values, significance[:,0], significance[:,1],
                             linestyle='', marker='o', label='S', color=colors[0], **kwargs)
    line_sp = axs[0].errorbar(values, significance_purity[:,0], significance_purity[:,1],
                             linestyle='', marker='o', label='S*P', color=colors[2], **kwargs)
    axs[1].set_xlabel('Selection' if sel_name is None else sel_name)
    axs[1].set_ylabel('Significance')
    axs[0].set_ylabel('Significance*Purity')
    axs[0].set_xlabel('Selection' if sel_name is None else sel_name)
    
    # Create second y-axis and plot the purity data
    ax2 = axs[1].twinx()
    line_p = ax2.errorbar(values, purity[:,0], purity[:,1],
                          color=colors[1], linestyle='', marker='o',
                          label='P', **kwargs)
    ax2.set_ylabel('Purity', color=colors[1])
    
    # Create common legend in the legend axis
    if fig is not None:
        lines = [line_s, line_p, line_sp]
        labels = ['Significance (S)', 'Purity (P)', 'Significance*Purity (S*P)']
        ax_legend.legend(lines, labels, loc='center', ncol=3, 
                        frameon=True, fancybox=False, shadow=False, fontsize='large')
    
    if fig is None:
        return axs, ax2
    return fig, axs, ax2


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
        return ax
    

def plot_dalitz(m1, m2, xlab='', ylab='', masses=None, boundary=False, 
                weights=None, log=False, logz=False, bininfo=False, 
                ax=None, **kwargs):
    """Draws a Dalitz plot of a three body decay. 
    Basically it is a 2d plotting function, but when the `masses` array is given (mother mass, mA, mB, mC), the boundary can also be shown. 

    Args:
        m1 (array): squared invariant mass on the x axis
        m2 (array): squared invariant mass on the y axis
        xlab (str, optional): x axis label. Defaults to ''.
        ylab (str, optional): y axis label. Defaults to ''.
        masses (list, optional): [mother, m1, m2, m3] masses, needed to draw the boundary. Defaults to None.
        boundary (bool, optional): draw the kinematic boundary (requires `masses`). Defaults to False.
        weights (array, optional): per-event weights. Defaults to None.
        log (bool, optional): log scale on both axes. Defaults to False.
        logz (bool, optional): log scale on the color axis. Defaults to False.
        bininfo (bool, optional): also return the histogram and its bin edges. Defaults to False.
        ax (axis, optional): axis of an already existing figure. Defaults to None.

    Raises:
        ValueError: if `boundary` is requested without exactly four `masses`
        ValueError: if the mother mass is smaller than the sum of the daughters masses

    Returns:
        tuple: (fig, ax), or (fig, ax, xedges, yedges, histogram) if `bininfo` is True
    """    
    # awkward to numpy if needed
    m1a = m1.to_numpy() if isinstance(m1, ak.highlevel.Array) else m1
    m2a = m2.to_numpy() if isinstance(m2, ak.highlevel.Array) else m2
    
    nan_indices = np.isnan(m1a) | np.isnan(m2a)
    
    m1a = m1a[~nan_indices]
    m2a = m2a[~nan_indices]
    weights = weights[~nan_indices] if weights is not None else None
    # plot range
    if boundary:
        # needs to draw 2 lines: 1 above the diagonal and the other one below with the phase space limits
        # x needs to run between m12min=m1+m2 and m12max=M-m3
        if masses is None or len(masses) != 4: 
            raise ValueError('Not enough masses to calculate the boundaries')
        if masses[0] < masses[1]+masses[2]+masses[3]:
            raise ValueError('The decay is kinematically not valid: M<m1+m2+m3. '\
                             'Be reminded that masses=[M,m1,m2,m3]')
        m1min = (masses[1]+masses[2])*(masses[1]+masses[2])
        m1max = (masses[0]-masses[3])*(masses[0]-masses[3])
        xwid = (m1max - m1min)
        xmin = m1min - 0.05*xwid
        xmax = m1max + 0.05*xwid
        m2min = (masses[3]+masses[2])*(masses[3]+masses[2])
        m2max = (masses[0]-masses[1])*(masses[0]-masses[1])
        ywid = (m2max - m2min)
        ymin = m2min - 0.05*ywid
        ymax = m2max + 0.05*ywid
    else:
        xwid = (m1a.max()-m1a.min())
        xmin = m1a.min() - 0.05*xwid
        xmax = m1a.max() + 0.05*xwid
        ywid = (m2a.max()-m2a.min())
        ymin = m2a.min() - 0.05*ywid
        ymax = m2a.max() + 0.05*ywid
    # wei = kwargs['weights'] if 'weights' in kwargs else None
    # den = kwargs['density'] if 'density' in kwargs else False
    # plot
    # create figure if not existing
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    #fig, ax = plt.subplots()
    # kwargs['norm'] = mpl.colors.Normalize(vmin=0)
    norm = LogNorm() if logz else mpl.colors.Normalize(vmin=0,vmax=kwargs.get('vmax', None))
    # Remove vmax from kwargs to avoid passing it twice
    kwargs_cleaned = {k: v for k, v in kwargs.items() if k != 'vmax'}
    h = ax.hist2d(m1a, m2a, cmin=1, range=[[xmin, xmax], [ymin, ymax]], weights=weights, norm=norm, **kwargs_cleaned)
    xedges = h[1]
    yedges = h[2]
    histogram = h[0]
    fig.colorbar(h[3], ax=ax, extend='max')
    if log:
        ax.set_yscale('log')
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    if boundary:
        # create an array with the X values:
        X = np.linspace(m1min, m1max, 10000)
        sqrtX = np.sqrt(X)
        # now calculate Ymin and Ymax
        est2, est3 = estar2(sqrtX, masses), estar3(sqrtX, masses)
        Ymin = np.power(est2+est3,2) - np.power(np.sqrt(est2*est2-masses[2]*masses[2])+ np.sqrt(est3*est3-masses[3]*masses[3]),2)
        Ymax = np.power(est2+est3,2) - np.power(np.sqrt(est2*est2-masses[2]*masses[2])- np.sqrt(est3*est3-masses[3]*masses[3]),2)
        ax.plot(X, Ymin, color='r')
        ax.plot(X, Ymax, color='r')
    if bininfo:
        return fig, ax, xedges, yedges, histogram
    else:
        return fig, ax


def plot_removed(data, selection, selection_label=None, 
                 yerr=False, name=None, unit=None, ax=None,
                 **kwargs):
    """Plots the histogram of the data and the data that has been removed by the selection

    Args:
        data (array): numpy array with the data
        selection (array): numpy array with the selection
        selection_label (str, optional): the name of the selection for the legend. Defaults to None.

    Returns:
        fig, ax: matplotlib figure and axis
    """
    label = kwargs.get('label', None)
    if label is None:
        label = 'data'
    else: 
        kwargs.pop('label')
    wei = None
    if 'weights' in kwargs:
        wei = kwargs['weights']
        kwargs.pop('weights')
    sel_wei = wei[~selection] if wei is not None else None
    fig, ax = plot_hist(data, yerr=yerr, name=name, unit=unit, label=label, 
                        weights=wei, **kwargs)
    sel_label = selection_label if selection_label is not None else '(removed)'
    ax.hist(data[~selection], label=label+' '+sel_label, weights=sel_wei, **kwargs)
    ax.legend()
    return fig, ax


def plot_signal_and_backgrond_distributions(data, variable, metric_variable,
                                            signal_range, sidebands_ranges, ax=None,
                                            **kwargs):
    """Plots signal and background distributions give the signal and sidebands 
    ranges

    Args:
        data (array): the numpy array with the data
        variable (str): the name of the variable to plot
        metric_variable (str): the name of the variable to cut on
        signal_range (list): a list with the signal range
        sidebands_ranges (array): a 2x2 list with the sidebands ranges `[sb1,sb2]`

    Returns:
        fig, ax: matplotlib figure and axis
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    signal = (signal_range[0] < data[metric_variable]) & \
             (data[metric_variable] < signal_range[1])
    sig_size = signal_range[1]-signal_range[0]
    side1  = (sidebands_ranges[0][0] < data[metric_variable]) & \
             (data[metric_variable] < sidebands_ranges[0][1])
    sb1_size= sidebands_ranges[0][1] - sidebands_ranges[0][0]
    side2  = (sidebands_ranges[1][0] < data[metric_variable]) & \
             (data[metric_variable] < sidebands_ranges[1][1])
    sb2_size= sidebands_ranges[1][1] - sidebands_ranges[1][0]
    sb_wei = sig_size/(sb1_size+sb2_size)
    ax.hist(np.concatenate((data[variable][signal],
                            data[variable][side1],
                            data[variable][side2])),
            weights=np.concatenate((np.ones_like(data[variable][signal]), 
                                    -np.ones_like(data[variable][side1])*sb_wei, 
                                    -np.ones_like(data[variable][side2])*sb_wei)),
            label='Signal', alpha=0.5, density=True, **kwargs)
    ax.hist(np.concatenate((data[variable][side1],
                            data[variable][side2])),
            weights=np.concatenate((np.ones_like(data[variable][side1])/sb1_size, 
                                    np.ones_like(data[variable][side2])/sb2_size)),
            label='Background', alpha=0.5, density=True, **kwargs)
    ax.legend()
    if fig is None:
        return ax
    return fig, ax


def plot_efficiency(passed, total, 
                    name=None, unit=None, 
                    ax=None, **kwargs):
    """Plots the efficiency distribution of two datasets

    Args:
        passed (array): array with the events that passed the selection
        total (array): array with the total events in the sample
        name (str, optional): the variable name. Defaults to None.
        unit (str, optional): the unit name. Defaults to None.
        ax (axis, optional): axis of an already existing figure. Defaults to None.

    Returns:
        fig, ax: figure and axis
    """
    rng = kwargs.get('range', None)
    weights = kwargs.get('weights', None)
    wpassed = weights[0] if weights is not None else None
    wtotal = weights[1] if weights is not None else None
    if 'weights' in kwargs:
        kwargs.pop('weights')
    if rng is None:
        xmin = np.min( [np.min(passed), np.min(total)] )
        xmax = np.max( [np.max(passed), np.max(total)] )
        rng = (xmin, xmax)
    bin_edges = np.linspace(rng[0], rng[1], kwargs.get('bins', 10))
    eff, eff_cl = get_efficiency(passed, total, bin_edges,
                                 weights_passed=wpassed, weights_total=wtotal)
    yerr = [eff - eff_cl[0], eff_cl[1] - eff]
    x = []
    for i in range(len(bin_edges)-1):
        x += [ak.mean(total[np.multiply(bin_edges[i] < total,
                                        total < bin_edges[i+1])])]
    xerr_lower = [x[i] - bin_edges[i] for i in range(len(x))]
    xerr_higher = [bin_edges[i+1]-x[i] for i in range(len(x))]
    for k in ['range', 'bins']:
        if k in kwargs.keys():
            kwargs.pop(k)
    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    ax.errorbar(x, eff, yerr=yerr, xerr=[xerr_lower, xerr_higher],
                linestyle='', marker='.', **kwargs)
    ax.set_ylabel('Efficiency')
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(f'{name}'+(f' [{unit}]' if unit is not None else ''))
    ax.set_xlim(rng[0], rng[1])
    ax.plot( ax.get_xlim(), [1,1], 'r--')
    return fig, ax if ax is None else ax


def plot_efficiency2d(passed, total, 
                    xname=None, xunit=None, 
                    yname=None, yunit=None, 
                    ax=None, **kwargs):
    """Plots the efficiency distribution of two datasets

    Args:
        passed (array): array with the events that passed the selection
        total (array): array with the total events in the sample
        name (str, optional): the variable name. Defaults to None.
        unit (str, optional): the unit name. Defaults to None.
        ax (axis, optional): axis of an already existing figure. Defaults to None.

    Returns:
        fig, ax: figure and axis
    """
    # extract weights
    weights = kwargs.get('weights', None)
    wpassed = weights[0] if weights is not None else None
    wtotal = weights[1] if weights is not None else None
    if 'weights' in kwargs:
        kwargs.pop('weights')
    # define binning scheme
    rng = kwargs.get('range', None)
    if rng is None:
        xmin = np.min( [np.min(passed[:, 0]), np.min(total[:, 0])] )
        xmax = np.max( [np.max(passed[:, 0]), np.max(total[:, 0])] )
        ymin = np.min( [np.min(passed[:, 1]), np.min(total[:, 1])] )
        ymax = np.max( [np.max(passed[:, 1]), np.max(total[:, 1])] )
        rng = ((xmin, xmax), (ymin, ymax))
    bins = kwargs.get('bins', 10)
    try: 
        xbins = bins[0]
        ybins = bins[1]
    except (TypeError, IndexError, KeyError): 
        xbins = bins
        ybins = bins
    # calculate histograms
    xbin_edges = np.linspace(rng[0][0], rng[0][1], xbins+1)
    ybin_edges = np.linspace(rng[1][0], rng[1][1], ybins+1)
    hpassed = np.histogram2d(passed[:, 0], passed[:, 1], bins=(xbins,ybins), range=rng, 
                             weights=wpassed)
    htotal = np.histogram2d(total[:, 0], total[:, 1], bins=(xbins,ybins), range=rng, 
                            weights=wtotal)
    hsumw2_total = np.histogram2d(total[:, 0], total[:, 1], bins=(xbins,ybins), range=rng,
                                  weights=(wtotal**2 if wtotal is not None else None) )
    # calculate efficiency
    eff, eff_cl = get_efficiency_array(np.matrix.flatten(hpassed[0]), 
                                       np.matrix.flatten(htotal[0]), 
                                       np.matrix.flatten(hsumw2_total[0]))
    # yerr = [eff - eff_cl[0], eff_cl[1] - eff]
    # plot efficiency
    # build efficiency matrix
    eff_matrix = np.transpose(np.reshape(eff, (xbins,ybins)))
    # yerr_matrix = [np.transpose(np.reshape(eff - eff_cl[0], (xbins,ybins))), 
    #                np.transpose(np.reshape(eff_cl[1] - eff, (xbins,ybins)))]
    # plot
    for k in ['range', 'bins']:
        if k in kwargs.keys():
            kwargs.pop(k)
    fig = None
    if ax is None:
        fig, ax = plot_2darray(eff_matrix, xbins=xbin_edges, ybins=ybin_edges, 
                               zrange=(0,1), colorbar_label='Efficiency')
    else:
        plot_2darray(eff_matrix, xbins=xbin_edges, ybins=ybin_edges, 
                     zrange=(0,1), colorbar_label='Efficiency', ax=ax)
    ax.set_xlabel(f'{xname}'+(f' [{xunit}]' if xunit is not None else ''))
    ax.set_ylabel(f'{yname}'+(f' [{yunit}]' if yunit is not None else ''))
    return fig, ax if ax is None else ax


def plot_efficiency_with_distribution(passed, total,
                                      name=None, unit=None,
                                      ax=None, **kwargs):
    """Plots the efficiency distribution of two datasets with the total 
    distribution overlaid

    Args:
        passed (array): array with the events that passed the selection
        total (array): array with the total events in the sample
        name (str, optional): the variable name. Defaults to None.
        unit (str, optional): the unit name. Defaults to None.
        ax (axis, optional): axis of an already existing figure. Defaults to None.

    Returns:
        fig, axs: figure and axes
    """
    kWeights = 'weights' in kwargs
    wpassed = kwargs['weights'][0] if kWeights else None
    wtotal  = kwargs['weights'][1] if kWeights else None
    if 'weights' in kwargs:
        kwargs.pop('weights')
    if ax is None:
        fig, ax = plot_hist(total, weights=wtotal,
                            name=name, unit=unit,
                            color='grey', alpha=0.5, histtype='fill',
                            **kwargs)
    else:
        _ = plot_hist(total, weights=wtotal,
                      name=name, unit=unit, ax=ax,
                      color='grey', alpha=0.5, histtype='fill',
                      **kwargs)
    ax2 = ax.twinx()
    _ = plot_efficiency(passed, total,
                        weights=(wpassed, wtotal) if kWeights else None,
                        label='efficiency', ax=ax2,
                        **kwargs)
    # legend
    handles1, labels1 =  ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles = handles1 + handles2
    labels = labels1 + labels2
    ax2.legend(handles, labels, loc='lower right')
    ax2.legend()
    try:
        fig.tight_layout()
        return fig, (ax, ax2)
    except Exception as e:
        warnings.warn(f"tight_layout() failed due to: {e}", RuntimeWarning)
        return (ax, ax2)


def plot_asymmetry2d(arr1, arr2, 
                     xname=None, xunit=None, 
                     yname=None, yunit=None, 
                     ax=None, **kwargs):
    
    """Plots the asymmetry between two datasets

    Args:
        arr1 (array): array with the events from the first sample
        arr2 (array): array with the events from the second sample
        xname (str, optional): the variable on the x axis name. Defaults to None.
        xunit (str, optional): the variable on the x axis unit name. Defaults to None.
        yname (str, optional): the variable on the y axis name. Defaults to None.
        yunit (str, optional): the variable on the y axis unit name. Defaults to None.
        ax (axis, optional): axis of an already existing figure. Defaults to None.

    Returns:
        fig, ax: figure and axis
    """
    # extract weights
    weights = kwargs.get('weights', None)
    warr1 = weights[0] if weights is not None else None
    warr2 = weights[1] if weights is not None else None
    if 'weights' in kwargs:
        kwargs.pop('weights')
    # define binning scheme
    rng = kwargs.get('range', None)
    if rng is None:
        xmin = np.min( [np.min(arr1[0]), np.min(arr2[0])] )
        xmax = np.max( [np.max(arr1[0]), np.max(arr2[0])] )
        ymin = np.min( [np.min(arr1[1]), np.min(arr2[1])] )
        ymax = np.max( [np.max(arr1[1]), np.max(arr2[1])] )
        rng = ((xmin, xmax), (ymin, ymax))
    bins = kwargs.get('bins', 10)
    try: 
        xbins = bins[0]
        ybins = bins[1]
    except (TypeError, IndexError, KeyError): 
        xbins = bins
        ybins = bins
    # calculate histograms
    xbin_edges = np.linspace(rng[0][0], rng[0][1], xbins+1)
    ybin_edges = np.linspace(rng[1][0], rng[1][1], ybins+1)
    harr1 = np.histogram2d(arr1[0], arr1[1], bins=(xbins,ybins), range=rng, 
                             weights=warr1)
    harr2 = np.histogram2d(arr2[0], arr2[1], bins=(xbins,ybins), range=rng, 
                            weights=warr2)
    # sum of squared weights per bin, needed for the uncertainties
    sumw2_1 = sumw2_2 = None
    if warr1 is not None:
        sumw2_1 = np.histogram2d(arr1[0], arr1[1], bins=(xbins,ybins), range=rng,
                                 weights=np.asarray(warr1)**2)[0].flatten()
    if warr2 is not None:
        sumw2_2 = np.histogram2d(arr2[0], arr2[1], bins=(xbins,ybins), range=rng,
                                 weights=np.asarray(warr2)**2)[0].flatten()
    # calculate asymmetry (NaN in the bins where both samples are empty)
    asym, _ = get_asymmetry_array(harr1[0].flatten(), harr2[0].flatten(),
                                  sumw2_1, sumw2_2)
    # plot asymmetry
    # build efficiency matrix
    asym_matrix = np.transpose(np.reshape(asym, (xbins,ybins)))
    # asym_err_matrix = [np.transpose(np.reshape(asym_err[0], (xbins,ybins))), 
    #                    np.transpose(np.reshape(asym_err[1], (xbins,ybins)))]
    # plot
    for k in ['range', 'bins']:
        if k in kwargs.keys():
            kwargs.pop(k)
    fig = None
    if ax is None:
        fig, ax = plot_2darray(asym_matrix, xbins=xbin_edges, ybins=ybin_edges, 
                               zrange=(-1,1), colorbar_label='Asymmetry')
    else:
        plot_2darray(asym_matrix, xbins=xbin_edges, ybins=ybin_edges, 
                     zrange=(-1,1), colorbar_label='Asymmetry', ax=ax)
    ax.set_xlabel(f'{xname}'+(f' [{xunit}]' if xunit is not None else ''))
    ax.set_ylabel(f'{yname}'+(f' [{yunit}]' if yunit is not None else ''))
    return fig, ax if ax is None else ax


def create_subplots(num_plots, figsize=(10, 6)):
    """Creates a figure and axes for a given number of plots

    Args:
        num_plots (int): The total number of plots to create.
        figsize (tuple, optional): The size of the overall figure, specified as (width, height). Default is (10, 6).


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
    # Adjust font size dynamically
    base_font_size = 14.0  # Base font size for titles and labels
    font_scale = max(1, math.sqrt(num_plots) / 2)  # Scale font size with sqrt(num_plots)
    plt.rcParams.update({'font.size': base_font_size / font_scale})
    # Create the figure and axes
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    # Flatten the axes array for easy iteration (even if it's 2D)
    axes = axes.flatten() if num_plots > 1 else [axes]
    # Turn off unused axes
    for ax in axes[num_plots:]:
        ax.set_visible(False)
    #plt.rcParams.update({'font.size': base_font_size})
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
        return ax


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
        return ax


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