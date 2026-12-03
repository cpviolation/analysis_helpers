"""HEP-specific plots (Dalitz, efficiency, asymmetry, selection metrics).

Re-exported from :mod:`analysis_helpers.plotting`.
"""
import awkward as ak
import matplotlib as mpl
import matplotlib.pyplot as plt
import warnings
import numpy as np
from matplotlib.colors import LogNorm
from .kinematics import estar2, estar3
from .efficiency import get_efficiency, get_efficiency_array, binomial_error
from .asymmetry import get_asymmetry_array
from .plotting_basic import _get_fig_ax, plot_hist, plot_2darray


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
                        weights=wei, ax=ax, **kwargs)
    sel_label = selection_label if selection_label is not None else '(removed)'
    # same binning as the full histogram
    hist_kwargs = {k: v for k, v in kwargs.items() if k not in ('bins', 'range')}
    xmin, xmax = ax.get_xlim()
    ax.hist(data[~selection], label=label+' '+sel_label, weights=sel_wei,
            bins=kwargs.get('bins', 100), range=kwargs.get('range', (xmin, xmax)),
            **hist_kwargs)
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
    fig, ax = _get_fig_ax(ax)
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
    bin_edges = np.linspace(rng[0], rng[1], kwargs.get('bins', 10) + 1)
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
    fig, ax = _get_fig_ax(ax)
    ax.errorbar(x, eff, yerr=yerr, xerr=[xerr_lower, xerr_higher],
                linestyle='', marker='.', **kwargs)
    ax.set_ylabel('Efficiency')
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(f'{name}'+(f' [{unit}]' if unit is not None else ''))
    ax.set_xlim(rng[0], rng[1])
    ax.plot( ax.get_xlim(), [1,1], 'r--')
    return fig, ax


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
    fig, ax = plot_2darray(eff_matrix, xbins=xbin_edges, ybins=ybin_edges,
                           zrange=(0,1), colorbar_label='Efficiency', ax=ax)
    ax.set_xlabel(f'{xname}'+(f' [{xunit}]' if xunit is not None else ''))
    ax.set_ylabel(f'{yname}'+(f' [{yunit}]' if yunit is not None else ''))
    return fig, ax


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
    fig, ax = plot_hist(total, weights=wtotal,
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
    try:
        fig.tight_layout()
        return fig, (ax, ax2)
    except Exception as e:
        warnings.warn(f"tight_layout() failed due to: {e}", RuntimeWarning)
        return fig, (ax, ax2)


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
    fig, ax = plot_2darray(asym_matrix, xbins=xbin_edges, ybins=ybin_edges,
                           zrange=(-1,1), colorbar_label='Asymmetry', ax=ax)
    ax.set_xlabel(f'{xname}'+(f' [{xunit}]' if xunit is not None else ''))
    ax.set_ylabel(f'{yname}'+(f' [{yunit}]' if yunit is not None else ''))
    return fig, ax
