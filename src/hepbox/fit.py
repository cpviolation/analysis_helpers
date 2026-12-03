from ._root_import import import_root_with_proxy
r, _HAS_ROOT = import_root_with_proxy()
import builtins
import math
import re
import warnings
import os
import numpy as np
import pandas as pd
import uproot
import matplotlib.pyplot as plt
import mplhep
from array import array
from .root_helpers import DefineTree, ROOT2MPLLineStyle, ROOT2MPLColor, ROOT2MPLText
from .utils import get_temporary_file_name
from .plotting import configure_plot_layout
import copy
from typing import Any, cast


from .fit_models import WS, FitModels, add_to_workspace  # noqa: F401  (moved; re-exported)



class FitUtils:
    """
    This class contains a few methods to extend RooFit capabilities

    Call: FitUtils(name)
    
    Functions:
        - getResiduals(frame, ranges)
        - plotFitAndResiduals(frame, name, title, tag, xSize, ySize)
        - getLegend({name: {index, color, style}})
        - getIntegralsAndEvents(model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName)
        - getSignificance(model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName)
        - getPurity(model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName)
        - fitToDataAlt(model, data, outname, kNLL, kChi, kMinos, kExtended, nthreads, ranges, poissonError, constraints, kSilent)
        - fitToData(model, data, outname, kNLL, kChi, kMinos, kExtended, nthreads, ranges, poissonError, constraints, kSilent)
        - combDataset(name, title, vars, category, dsets)
        - SaveFitResults(res, oname, verbose)
        - FixVariables(pdf, fix=True, verbose=True)
        - GetVarsList(ws, vlist)
        - GetVarsSet(ws, vlist)
        - SetVarsPrintDigits(ws, ndig)
        - Sweights(ws, data, model, pdfs, nevs, verbose)
        - resultsToDictionary(resfile)
        - searchForFitProblems(resfile)
        - GetWorkspaceFromFile(ws_name, file_name)
    """
    def __init__( self, _name='FitUtils' ):
        """Initialise the utilities.

        Args:
            _name (str, optional): a name for this instance. Defaults to ``'FitUtils'``.
        """
        self.name = _name

    # This function returns a RooPlot with the residuals
    def getResiduals(self, frame, ranges=None):
        """Returns a RooPlot with the residuals

        Args:
            frame (RooFrame): a RooFit frame where the residuals will be plotted
            ranges (list, optional): A list with the defined fit ranges to plot for the RooFrame variable. Defaults to None.

        Returns:
            dict( frame, objs): a dictionary with the RooPlot with the residuals (frame) and the list of objects to be added to the canvas (objs)
        """
        # create a list of extra object to return with the canvas
        extra = []
        # the actual frame with residuals
        frameRes = frame.getPlotVar().frame()
        if ranges is not None:
            dataHist = frame.getHist(frame.getObject(0).GetName())
            curves, hresid = [], []
            for i in range(1, len(ranges)+1):
                curves += [frame.getObject(i)]
                hresid += [dataHist.makePullHist(curves[i-1], True)]
                for j in range(hresid[i-1].GetN()):
                    hresid[i-1].SetPointError(j, 0., 0., 0., 0.)
                frameRes.addObject(hresid[i-1], "PZ")
        else:
            resHist = frame.pullHist()
            for i in range(0, resHist.GetN()):
                resHist.SetPointError(i, 0., 0., 0., 0.)
            frameRes.addObject(resHist, "PZ")
        frameRes.SetMinimum(-5.)
        frameRes.SetMaximum(+5.)
        frameRes.SetTitle("")
        frameRes.GetYaxis().SetNdivisions(110)
        frameRes.GetYaxis().SetLabelSize(0.)
        frameRes.GetYaxis().SetTitle("Pull")
        frameRes.GetYaxis().CenterTitle()
        frameRes.GetYaxis().SetTitleSize(0.17)
        frameRes.GetYaxis().SetTitleOffset(0.38)
        frameRes.GetXaxis().SetNdivisions(frame.GetXaxis().GetNdivisions())

        # axis on top of the frame
        xup = r.TGaxis(-0.05, 5., 0.05, 5., -0.05, 0.05, 510, "-")
        xup.SetLabelSize(0.)
        xup.SetNdivisions(frame.GetXaxis().GetNdivisions())
        # axis right of the frame
        #        yright = TGaxis(0.05,-5.,0.05,5.,-5.,5.,510,"+L")
        #        yright.SetLabelSize(0.)
        #        yright.SetNdivisions(110)
        frameRes.addObject(xup)
        #        frameRes.addObject(yright)
        extra.append(xup)
        #        extra.append(yright)

        # line to show residuals +3
        lResup = r.TLine(frameRes.getPlotVar().getMin(),3., frameRes.getPlotVar().getMax(),3.)
        lResup.SetLineColor(r.kRed)
        # line to show residuals -3
        lResdw = r.TLine(frameRes.getPlotVar().getMin(),-3., frameRes.getPlotVar().getMax(),-3.)
        lResdw.SetLineColor(r.kRed)
        frameRes.addObject(lResup)
        frameRes.addObject(lResdw)
        extra.append(lResup)
        extra.append(lResdw)

        # axis labels
        xLabel = frameRes.getPlotVar().getMin() - 0.01*(frameRes.getPlotVar().getMax()-frameRes.getPlotVar().getMin())
        labdw = r.TLatex(xLabel,-3.,"-3")
        labdw.SetTextSize(0.16)
        labdw.SetTextAlign(32)
        labmid = r.TLatex(xLabel, 0.," 0")
        labmid.SetTextSize(0.16)
        labmid.SetTextAlign(32)
        labup = r.TLatex(xLabel, 3.,"+3")
        labup.SetTextSize(0.16)
        labup.SetTextAlign(32)
        frameRes.addObject(labdw)
        frameRes.addObject(labmid)
        frameRes.addObject(labup)
        extra.append(labdw)
        extra.append(labmid)
        extra.append(labup)
        return dict(frame=frameRes, objs=extra)

    # This function plots the fit results with the residuals
    def plotFitAndResiduals(self, frame, name = 'cFit', title = 'Fit Results', 
                            tagLeft = [''], tagRight = [''], xSize = 600, ySize = 640, 
                            Blind=False, semilog=False, ranges=None):
        """This function plots the fit results with the residuals

        Args:
            frame (RooPlot): the Roofit frame where the fit results will be plotted
            name (str, optional): Name of the canvas. Defaults to 'cFit'.
            title (str, optional): Title of the canvas. Defaults to 'Fit Results'.
            tagLeft (list, optional): Labels added on the top left of the canvas. Defaults to [''].
            tagRight (list, optional): Labels added on the top right of the canvas. Defaults to [''].
            xSize (int, optional): Width of the canvas. Defaults to 600.
            ySize (int, optional): Height of the canvas. Defaults to 640.
            Blind (bool, optional): Do not plot the y axis labels. Defaults to False.
            semilog (bool, optional): Set the y-axis to log scale. Defaults to False.
            ranges (list, optional): A list with the defined fit ranges to plot for the RooFrame variable. Defaults to None.

        Returns:
            dict(canvas, extra): A dictionary with the canvas and the list of objects to be added to the canvas (extra)
        """
        # create a list of extra object to return with the canvas
        extra = []
        lat = r.TLatex()
        lat.SetTextSize(0.06)
        lat.SetTextAlign(13)
        xLatLeft = frame.GetXaxis().GetXmin() + 0.05*( frame.GetXaxis().GetXmax()- frame.GetXaxis().GetXmin() )
        xLatRight = frame.GetXaxis().GetXmin() + 0.95*( frame.GetXaxis().GetXmax()- frame.GetXaxis().GetXmin() )
        yLat = (0.7 if semilog else 0.96)*frame.GetMaximum()
        extra.append(lat)

        # Blind
        if Blind:
            frame.GetYaxis().SetLabelSize(0)
            frame.GetYaxis().SetTickLength(0)

        c = r.TCanvas(name,title,xSize,ySize)
        c.Divide(2)
        c.GetPad(1).SetPad(0.0,0.0,1.0,0.8)
        c.GetPad(2).SetPad(0.0,0.8,1.0,1.0)
        c.GetPad(1).SetLeftMargin(0.15)
        c.GetPad(2).SetLeftMargin(0.15)
        c.GetPad(2).SetBottomMargin(0.0)
        c.GetPad(1).SetTopMargin(0.0)
        c.cd(1)
        frame.Draw()
        if semilog: c.GetPad(1).SetLogy()
        if isinstance(tagLeft, str):
            lat.DrawLatex(xLatLeft,yLat,tagLeft)
        else:
            for i in range(len(tagLeft)):
                lat.DrawLatex(xLatLeft,yLat*(1-float(i)/10),tagLeft[i])
        lat.SetTextAlign(33)
        if isinstance(tagRight, str):
            lat.DrawLatex(xLatRight,yLat,tagRight)
        else:
            for i in range(len(tagRight)):
                lat.DrawLatex(xLatRight,yLat*(1-float(i)/10),tagRight[i])
        c.cd(2)
        frameRes = self.getResiduals(frame,ranges)
        frame_res = cast(Any, frameRes['frame'])
        frame_res.Draw()
        c.Update()
        extra.append(frameRes)

        return dict(canvas=c, extra=extra)


    def plotFitAndResidualsPad(self, frame, pad, tagLeft='', tagRight='', semilog=False, Blind=False, ranges=None):
        """This function plots the fit results with the residuals in two pads

        Args:
            frame (RooPlot): The Roofit frame where the fit results will be plotted
            pad (TPad): The pad where the fit results will be plotted
            tagLeft (str, optional): Labels added on the top left of the canvas. Defaults to [''].
            tagRight (list, optional): Labels added on the top right of the canvas. Defaults to [''].
            semilog (bool, optional): Set the y-axis to log scale. Defaults to False.
            Blind (bool, optional): Do not plot the y axis labels. Defaults to False.
            ranges (list, optional): A list with the defined fit ranges to plot for the RooFrame variable. Defaults to None.

        Returns:
            (list): the list with the extra objects created. Should be added to the `canvas['extra']` list.
        """
        # create a list of extra object to return with the canvas
        extra = []
        lat = r.TLatex()
        lat.SetTextSize(0.06)
        lat.SetTextAlign(13)
        xLatLeft = frame.GetXaxis().GetXmin() + 0.05*( frame.GetXaxis().GetXmax()- frame.GetXaxis().GetXmin() )
        xLatRight = frame.GetXaxis().GetXmin() + 0.95*( frame.GetXaxis().GetXmax()- frame.GetXaxis().GetXmin() )
        yLat = (0.7 if semilog else 0.96)*frame.GetMaximum()
        extra.append(lat)

        # Blind
        if Blind:
            frame.GetYaxis().SetLabelSize(0)
            frame.GetYaxis().SetTickLength(0)

        pad.Divide(2)
        pad.GetPad(1).SetPad(0.0,0.0,1.0,0.8)
        pad.GetPad(2).SetPad(0.0,0.8,1.0,1.0)
        pad.GetPad(1).SetLeftMargin(0.15)
        pad.GetPad(2).SetLeftMargin(0.15)
        pad.GetPad(2).SetBottomMargin(0.0)
        pad.GetPad(1).SetTopMargin(0.0)
        pad.GetPad(1).cd()
        frame.Draw()
        if semilog: pad.GetPad(1).SetLogy()
        lat.DrawLatex(xLatLeft,yLat,tagLeft)
        lat.SetTextAlign(33)
        lat.DrawLatex(xLatRight,yLat,tagRight)
        pad.GetPad(2).cd()
        frameRes = self.getResiduals(frame,ranges)
        frame_res = cast(Any, frameRes['frame'])
        frame_res.Draw()
        extra.append(frameRes)

        return extra
    
    def pull_array(self, hist, model, scale_factor=None, poisson=True, data_errors=None):
        """Calculate pulls of data and model

        Args:
            hist (tuple): tuple containing (data_counts, data_bins) arrays from histogram
            model (array): model values to compare against data
            scale_factor (float, optional): scaling factor for model values. If None, uses bin width. Defaults to None.
            poisson (bool, optional): Use Poisson error for the counts. Defaults to True.
            data_errors (tuple, optional): Lower and upper uncertainties for the data counts.

        Returns:
            tuple: the normalised pulls and the bin centers
        """
        # get histogram from data
        data_counts, data_bins = hist
        # get values of model in bin centers
        bins_centers = np.array([0.5*(data_bins[i]+data_bins[i+1]) for i in range(data_bins.size-1)])
        # integral of model is 1, need to scale to data
        sf = (data_bins[1]-data_bins[0]) if scale_factor is None else scale_factor
        model_counts = model * sf
        # calculate pulls
        pull = data_counts - model_counts
        if data_errors is None:
            data_err_low = data_err_high = np.sqrt(data_counts)
        else:
            data_err_low, data_err_high = data_errors
        data_err = np.where(pull >= 0, data_err_low, data_err_high)
        for i in range(len(data_err)):
            if data_err[i] == 0: data_err[i] = 1.
        norm_pull = pull / data_err
        norm_pull = np.where(np.isnan(norm_pull), 0.0, norm_pull)
        return norm_pull, bins_centers

    @staticmethod
    def _get_data_bin_errors(data_hist):
        """Return the lower and upper bin uncertainties stored in a RooHist."""
        n_points = int(data_hist.GetN())
        return (
            np.array([data_hist.GetErrorYlow(i) for i in range(n_points)]),
            np.array([data_hist.GetErrorYhigh(i) for i in range(n_points)]),
        )
    

    def plotFitAndResidualsMPL(self, frame, axes=None, labels=None):
        """Plot the fit results with the residuals using matplotlib

        The LHCb2 mplhep style is applied to the figure created here only; the global
        matplotlib style is not changed. Axes passed in with `axes` keep their own style.
        Use `hepbox.use_lhcb_style()` to set the style for the whole session.

        Args:
            frame (RooPlot): the Roofit frame where the fit results will be plotted
            axes (axes, optional): axes where to plot. Defaults to None.
            labels (list, optional): labels of the plotted components. Defaults to None.

        Returns:
            tuple: the figure and the axes
        """
        # convert the RooFit objects to numpy arrays
        nItems = int(frame.numItems())
        tmp_file_name = get_temporary_file_name()
        rf = r.TFile(tmp_file_name,'recreate')
        rf.cd()
        for i in range(nItems):
            frame.getObject(i).Write()
        rf.Close()
        uprf = uproot.open(tmp_file_name)
        try:
            uprf_any = cast(Any, uprf)
            his = uprf_any[frame.getObject(0).GetName()].to_numpy()
            grs = []
            for i in range(1,nItems):
                frObj = frame.getObject(i)
                _gr = uprf_any[frObj.GetName()].to_hist(his[1]).to_numpy()
                grs.append( {
                    'x': [0.5*(_gr[1][i]+_gr[1][i+1]) for i in range(len(_gr[1])-1)],
                    'y': _gr[0],
                    'title': frObj.GetTitle(),
                    'linestyle': ROOT2MPLLineStyle(frObj.GetLineStyle()),
                    'color': ROOT2MPLColor(r.gROOT.GetColor(frObj.GetLineColor()))
                } )
        finally:
            uprf_any = cast(Any, uprf)
            if hasattr(uprf_any, 'close'):
                uprf_any.close()
        data_errors = self._get_data_bin_errors(frame.getObject(0))
        # Plotting (the LHCb2 style applies to this figure only, the global style is untouched)
        fig = None
        with plt.style.context(mplhep.style.LHCb2):
            if axes is None:
            #     fig, ax = plt.subplots(2,1,figsize=(8,6),sharex=True, gridspec_kw={'height_ratios': [3, 1]})
                fig = plt.figure()
                gs = fig.add_gridspec(ncols=1,nrows=2,height_ratios=[1, 3],hspace=None)
                # Create the axes and impose the sharing of the x axis
                axs = gs.subplots(sharex='col')
                if isinstance(axs, np.ndarray):
                    ax1, ax2 = axs.tolist()
                else:
                    raise TypeError('Expected two matplotlib axes from GridSpec.subplots')
            else:
                ax1, ax2 = axes
            # plot the histogram of the data
            mplhep.histplot(his,yerr=data_errors,histtype='errorbar',color='black',label='data' if labels is None else labels[0],ax=ax2)
            ax2.set_xlabel( ROOT2MPLText(frame.GetXaxis().GetTitle()) )
            ax2.set_ylabel( ROOT2MPLText(frame.GetYaxis().GetTitle()) )
            ax2.set_xlim(his[1][0],his[1][-1])
            ax2.set_ylim(bottom=0)
            # plot the model
            for i, gr in enumerate(grs):
                ax2.plot(gr['x'],gr['y'],
                         linestyle=gr['linestyle'],
                         color=gr['color'],
                         label=gr['title'] if labels is None else (labels[i+1] if i+1<len(labels) else None))
            ax2.legend()
            # create the array of the pulls
            pullA, bin_centers = self.pull_array(
                his, grs[-1]['y'], scale_factor=1, data_errors=data_errors)
            # set limits for the pull plot and label
            ax1.set_xlim(his[1][0],his[1][-1])
            ax1.set_ylim(-5,5)
            ax1.set_ylabel('Pull')
            # plot the pulls
            ax1.bar(bin_centers, pullA, width=his[1][1]-his[1][0], edgecolor="white", linewidth=1)
            # plot the lines at 0, +/- 3
            ax1.plot(ax1.get_xlim(),[0,0],'k', lw=1)
            ax1.plot(ax1.get_xlim(),[3,3]  ,'r', lw=1)
            ax1.plot(ax1.get_xlim(),[-3,-3],'r', lw=1)
            # remove x-axis labels from ax1 (residuals plot)
            ax1.set_xticklabels([])
            # add legend
            ax2.legend()
            # add chi2 with automatic positioning
            ax2.annotate(r'$\chi^2/n_{dof}$ = '+f'{np.square(pullA).sum():.1f}/{his[1].size-2}', 
                        xy=(0.98, 0.98), xycoords='axes fraction',
                        fontsize=24, ha='right', va='top')
        if fig is None:
            return (ax1, ax2)
        return fig, (ax1, ax2)
    

    # Draw a legend
    def getLegend( self, elements, name = 'cLegend', xlow = 0.6, ylow = 0.4, xmax = 0.95, ymax = 0.95 ):
        """Draw a legend

        Args:
            elements (dict): A dictionary of the elements to be added to the legend in this format `{ name: {index, color, style} }`.
            name (str, optional): The name of the r.TPad containing the legend. Defaults to 'cLegend'.
            xlow (float, optional): Minimum x (NDC) of the legend box. Defaults to 0.6.
            ylow (float, optional): Minimum y (NDC) of the legend box. Defaults to 0.4.
            xmax (float, optional): Maximum x (NDC) of the legend box. Defaults to 0.95.
            ymax (float, optional): Maximum y (NDC) of the legend box. Defaults to 0.95.

        Returns:
            (dict): a dictionary with the r.TPad (`legend`) containing the legend and the extra objects created (`extra`).
        """
        # elements = { name: {position, color, style} }
        #  r.TPad
        # Create a r.TPad containing the legend
        leg = r.TPad(name,name,xlow,ylow,xmax,ymax)
        leg.Draw()
        leg.cd()
        leg.SetFillStyle(4000)
        # for each element draw a box and write some text in the order specified by element's order
        t = r.TLatex()
        t.SetTextAlign(12)
        t.SetTextSize(0.08)
        # n+1: step = 1/n
        n = len(elements)
        boxes = {}
        for var, args in elements.items():
            boxes.update( { var+'_border': r.TBox(0.1, 1./n*(0.1+args['Index']), 0.28, 1./n*(0.9+args['Index'])) } )
            boxes.update( { var: r.TBox(0.105, 1./n*(0.1+args['Index'])+0.01, 0.275, 1./n*(0.9+args['Index'])-0.01) } )
            boxes[var+'_border'].SetFillColor(r.kBlack)
            if 'FillColor' in args: boxes[var].SetFillColor(args['FillColor'])
            if 'LineColor' in args: boxes[var].SetLineColor(args['LineColor'])
            if 'FillStyle' in args: boxes[var].SetFillStyle(args['FillStyle'])
            if 'LineStyle' in args: boxes[var].SetLineStyle(args['LineStyle'])
            if 'DrawOption' in args: boxes[var].SetDrawOption(args['DrawOption'])
            boxes[var+'_border'].Draw()
            boxes[var].Draw()
            t.DrawLatexNDC(0.3, 1./n*(0.5+args['Index']), args['Latex'] if 'Latex' in args.keys() else var)
        return dict(legend=leg, extra=[t,boxes])

    # Get Integrals and number of events
    @staticmethod
    def _yield_correlation(fit_result, *yield_names):
        """Correlation between two fitted yields, from a RooFitResult (0 if unavailable).

        Args:
            fit_result (RooFitResult or None): the result of the fit.
            *yield_names (str): the names of the two yield variables.

        Returns:
            float: the correlation coefficient, or 0 if there is no fit result or one of the
            yields was not floating in the fit (a fixed yield has no correlation).
        """
        if fit_result is None:
            return 0.
        floating = fit_result.floatParsFinal()
        if any(not floating.find(n) for n in yield_names):
            return 0.
        return float(fit_result.correlation(*yield_names))

    def getIntegralsAndEvents(self, model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName,
                              fit_result=None):
        """Get integrals and number of events for signal and background

        Args:
            model (RooAbsPdf): the fit model
            xmin (float): minimum x value
            xmax (float): maximum x value
            varName (str): name of the variable
            sigName (str): name of the signal component
            bkgName (str): name of the background component
            sigEvName (str): name of the signal event variable
            bkgEvName (str): name of the background event variable
            fit_result (RooFitResult, optional): the result of the fit. If given, the error of the
                total yield includes the correlation between the signal and background yields,
                $$\\sigma_T^2 = \\sigma_S^2 + \\sigma_B^2 + 2\\rho\\sigma_S\\sigma_B$$.
                Without it the two yields are assumed uncorrelated. Defaults to None.

        Returns:
            dict: a dictionary with the integrals and number of events for signal, background and total.
            Each entry has ``value``, ``error`` and ``integral``; the ``Total`` entry also has ``correlation``
            (the signal-background correlation used, 0 without ``fit_result``).
        """
        # get signal and background distributions:
        sig = model.getComponents().find(sigName)
        bkg = model.getComponents().find(bkgName)
        # get number of events
        ns = model.getVariables().find(sigEvName)
        nb = model.getVariables().find(bkgEvName)
        # get main variable
        x = model.getVariables().find(varName)
        x.setRange("signal",xmin,xmax)
        # evaluate integrals
        sigFullInt = sig.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Full")
        bkgFullInt = bkg.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Full")
        totFullInt = model.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Full")
        sigInt = sig.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"signal")
        bkgInt = bkg.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"signal")
        totInt = model.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"signal")
        # calculate significance and its error
        # first store number of events and error in defined signal region
        Sig, Bkg, Tot, SigErr, BkgErr, TotErr = 0., 0., 0., 0., 0., 0.
        Sig = sigInt.getVal()/sigFullInt.getVal() * ns.getVal()
        SigErr = sigInt.getVal()/sigFullInt.getVal() * ns.getError()
        Bkg = bkgInt.getVal()/bkgFullInt.getVal() * nb.getVal()
        BkgErr = bkgInt.getVal()/bkgFullInt.getVal() * nb.getError()
        Tot = totInt.getVal()/totFullInt.getVal() * (ns.getVal() + nb.getVal())
        rho = self._yield_correlation(fit_result, sigEvName, bkgEvName)
        TotErr = totInt.getVal()/totFullInt.getVal() * math.sqrt(
            max(ns.getError()**2 + nb.getError()**2 + 2. * rho * ns.getError() * nb.getError(), 0.) )
        # store in a dictionary
        values = {'Signal': {'value':Sig, 'error':SigErr,'integral': sigInt.getVal()},
                  'Background': {'value':Bkg, 'error':BkgErr,'integral': bkgInt.getVal()},
                  'Total': {'value':Tot, 'error':TotErr,'integral': totInt.getVal(), 'correlation': rho} }
        return values

    # Integrate a pdf within two values
    def getIntegral(self, pdf, x, xmin, xmax, rangeName='intRange'):
        """Get the integral of a pdf over a specified range

        Args:
            pdf (RooAbsPdf): the pdf to integrate
            x (RooRealVar): the variable to integrate over
            xmin (float): the minimum x value
            xmax (float): the maximum x value
            rangeName (str, optional): the name of the integration range. Defaults to 'intRange'.

        Returns:
            float: the value of the integral
        """
        x.setRange(rangeName,xmin,xmax)
        ival = pdf.createIntegral(r.RooArgSet(x),r.RooArgSet(x),rangeName).getVal()
        return ival

    # Get Integrals and number of events
    def getIntegralsAndEventsBis(self, data, model, xmin, xmax, varName, pdfNames = [{'name': '', 'nevName': ''}]):

        """Get integrals and event yields in the full range and in a signal region, for any number of pdfs.

        Args:
            data (RooAbsData): the dataset (provides the total number of events).
            model (RooAbsPdf): the full model.
            xmin (float): lower edge of the signal region.
            xmax (float): upper edge of the signal region.
            varName (str): name of the observable.
            pdfNames (list, optional): list of ``{'name': pdf name, 'nevName': yield variable name}``
                dictionaries, one per component.

        Note:
            The error of the ``'total'`` yield is Poisson, ``sqrt(sumEntries)`` of the data, whereas
            :meth:`getIntegralsAndEvents` uses the fit errors of the yields.

        Returns:
            dict: ``{'Integrals': ..., 'Nevs': ...}``, each keyed by component name and ``'total'``,
            with ``'Full'`` and ``'Signal'`` entries (``{'val', 'err'}`` for the yields).
        """
        pdfs, nevVars = {}, {}
        for pdf in pdfNames:
          # get signal and background distributions:
          pdfs[pdf['name']] = model.getComponents().find(pdf['name'])
          # get number of events
          nevVars[pdf['name']] = model.getVariables().find(pdf['nevName'])

        # get main variable
        x = model.getVariables().find(varName)
        x.setRange("Signal",xmin,xmax)

        # evaluate integrals
        integrals = {}
        for pdf in pdfNames:
          pname = pdf['name']
          integrals[pname] = { 'Full': pdfs[pname].createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Full"),
                               'Signal': pdfs[pname].createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Signal") }
        integrals['total'] = { 'Full': model.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Full"),
                               'Signal': model.createIntegral(r.RooArgSet(x),r.RooArgSet(x),"Signal") }

        # calculate significance and its error
        # first store number of events and error in defined signal region
        Nevs = {}
        Nevs['total'] = {'Full': {'val': data.sumEntries(), 'err': math.sqrt(data.sumEntries())},
                         'Signal': {'val': integrals['total']['Signal'].getVal()/integrals['total']['Full'].getVal()*data.sumEntries(),
                                    'err': integrals['total']['Signal'].getVal()/integrals['total']['Full'].getVal()*math.sqrt(data.sumEntries())} }
        for pdf in pdfNames:
          pname = pdf['name']
          Nevs[pname] = {'Full': {'val': nevVars[pname].getVal(),
                                  'err': nevVars[pname].getError()},
                         'Signal': {'val': integrals[pname]['Signal'].getVal()/integrals[pname]['Full'].getVal()*nevVars[pname].getVal(),
                                    'err': integrals[pname]['Signal'].getVal()/integrals[pname]['Full'].getVal()*nevVars[pname].getError()} }

        return { 'Integrals': integrals, 'Nevs': Nevs }



    # Significance
    def getSignificance(self, model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName,
                        definition='signal_error', fit_result=None):
        """Get the significance of the signal in a window.

        Three definitions are available (``S`` and ``B`` are the fitted signal and background yields
        scaled to ``[xmin, xmax]``):

        - ``'signal_error'`` (default): $$\\frac{S}{\\sigma_S}$$ where $$\\sigma_S$$ is the fit uncertainty
          of the signal yield, scaled in the same way. The fit uncertainty already contains the
          correlation with the background yield, and the scaling cancels, so this is
          ``ns / error(ns)`` for **any** window. Its uncertainty is not defined and is set to 0.
        - ``'poisson'``: $$\\frac{S}{\\sqrt{S+B}}$$ in the window. Its uncertainty is propagated from the
          yield errors (with their correlation if ``fit_result`` is given).
        - ``'legacy'``: $$\\frac{S}{\\sigma_T}$$ where $$\\sigma_T$$ is the scaled error of the total yield,
          the definition used before 0.2.1. Kept to reproduce old results.

        Args:
            model (RooAbsPdf): the model
            xmin (float): the minimum of the variable in the required range
            xmax (float): the maximum of the variable in the required range
            varName (str): the variable name
            sigName (str): the signal PDF name
            bkgName (str): the background PDF name
            sigEvName (str): the signal yield variable name
            bkgEvName (str): the background yield variable name
            definition (str, optional): ``'signal_error'``, ``'poisson'`` or ``'legacy'``.
                Defaults to ``'signal_error'``.
            fit_result (RooFitResult, optional): the fit result, to include the correlation between the
                signal and background yields (``'poisson'`` and ``'legacy'``). Defaults to None.

        Raises:
            ValueError: if ``definition`` is not one of the above.

        Returns:
            RooRealVar: the significance stored in a RooRealVar
        """
        if definition not in ('signal_error', 'poisson', 'legacy'):
            raise ValueError(f"Unknown definition {definition!r}: use 'signal_error', 'poisson' or 'legacy'")
        # Get Number Events from fit
        events = self.getIntegralsAndEvents(model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName,
                                            fit_result=fit_result)
        Sig, SigErr = events['Signal']['value'], events['Signal']['error']
        Bkg, BkgErr = events['Background']['value'], events['Background']['error']
        rho = events['Total']['correlation']
        if definition == 'signal_error':
            S = Sig / SigErr if SigErr > 0 else float('inf')
            Serr = 0.
        elif definition == 'poisson':
            tot = Sig + Bkg
            S = Sig / math.sqrt(tot) if tot > 0 else 0.
            if tot > 0:
                dS = (Sig + 2. * Bkg) / (2. * tot**1.5)
                dB = -Sig / (2. * tot**1.5)
                Serr = math.sqrt(max((dS * SigErr)**2 + (dB * BkgErr)**2 + 2. * dS * dB * rho * SigErr * BkgErr, 0.))
            else:
                Serr = 0.
        else:  # legacy
            TotErr = events['Total']['error']
            S = Sig / TotErr
            Serr = SigErr / TotErr
        # store in r.RooRealVar
        significance = r.RooRealVar("significance", "significance", 0., 1.e4)
        significance.setVal(S)
        significance.setError(Serr)
        return significance
    # Purity
    def getPurity(self, model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName, fit_result=None):
        """Get the purity of the signal, defined as $$\\frac{S}{S+B}$$

        Args:
            model (RooAbsPdf): the model
            xmin (float): the minimum of the variable in the required range
            xmax (float): the maximum of the variable in the required range
            varName (str): the variable name
            sigName (str): the signal PDF name
            bkgName (str): the background PDF name
            sigEvName (str): the signal yield variable name
            bkgEvName (str): the background yield variable name
            fit_result (RooFitResult, optional): the fit result. If given, the uncertainty includes the
                correlation between the signal and background yields. Defaults to None (uncorrelated).

        Returns:
            RooRealVar: the purity stored in a RooRealVar
        """

        # Get Number Events from fit
        events =  self.getIntegralsAndEvents(model, xmin, xmax, varName, sigName, bkgName, sigEvName, bkgEvName,
                                             fit_result=fit_result)

        # Evaluate purity
        Sig, SigErr, Bkg, BkgErr = events['Signal']['value'], events['Signal']['error'], events['Background']['value'], events['Background']['error']
#        print(Sig, SigErr, Bkg, BkgErr)
        P =  Sig/ (Sig+ Bkg )
#        Perr = 1./(Sig+Bkg) * sqrt( SigErr*SigErr + (Sig*Sig/(Sig+Bkg)/(Sig+Bkg))*(SigErr*SigErr + BkgErr*BkgErr) );
        # dP/dS = B/(S+B)^2, dP/dB = -S/(S+B)^2; the yields are correlated with coefficient rho
        rho = events['Total']['correlation']
        Perr = 1./pow(Sig+Bkg,2) * math.sqrt(max(
            SigErr*SigErr*Bkg*Bkg + Sig*Sig*BkgErr*BkgErr - 2.*rho*Sig*Bkg*SigErr*BkgErr, 0.))

        # store in r.RooRealVar
        purity = r.RooRealVar("purity", "purity",0.,1.)
        purity.setVal(P)
        purity.setError(Perr)
        return purity

    def fitToData(self, model, data, roofit_options=None, outname="",
                    kNLL=True, kChi=False, kMinos=False, kSilent=False ):
        """Fit the model to the data

        Args:
            model (RooAbsPdf): the model to fit
            data (RooDataSet): the data to fit
            roofit_options (list, optional): options for the fit. Defaults to r.RooLinkedList().
            outname (str, optional): the filename where to store the fit results. Defaults to "".
            kNLL (bool, optional): whether to use the negative log-likelihood for the fit. Defaults to True.
            kChi (bool, optional): whether to use the chi-squared for the fit. Defaults to False.
            kMinos (bool, optional): whether to use the MINOS algorithm for the fit. Defaults to False.
            kSilent (bool, optional): whether to run the fit in silent mode. Defaults to False.

        Raises:
            e: exception 

        Returns:
            RooFitResult: the result of the fit
        """        

        fit_opts = []
        if roofit_options is not None:
            for opt in roofit_options:
                fit_opts.append(opt)

        if not(kNLL or kChi): return 0

        # weighted data need a weight-aware error treatment, otherwise the errors are wrong
        # (binned RooDataHist are always 'weighted' and use Poisson errors: no warning there)
        if data.isWeighted() and not isinstance(data, r.RooDataHist) and \
                not any(str(o.GetName()) in ('SumW2Error', 'AsymptoticError') for o in fit_opts):
            warnings.warn(f"Data {data.GetName()} is weighted but no SumW2Error/AsymptoticError option was given: "
                          "the parameter uncertainties are not corrected for the weights", RuntimeWarning)

        res = r.RooFitResult()
        timer = r.TStopwatch()
        
        try:
            # Timer
            timer.Start()

            # Define the fit variables
            fitStatus = -1

            # Minimization
            # Set error type
            fit_opts.append(r.RooFit.Save())
            if kSilent:
                print('Running fit in "Silent" mode')
                r.RooMsgService.instance().setGlobalKillBelow(r.RooFit.ERROR)
                fit_opts.append(r.RooFit.PrintLevel(-1))
            
            res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)

            # Check the status of the fit and perform again if needed
            covQual = res.covQual()
            fitStatus = res.status()
            nFit=1
            while (fitStatus or covQual!=3) and nFit<20:
                res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
                covQual = res.covQual()
                fitStatus = res.status()
                nFit = nFit+1

            # run the fit one more time to check stability
            res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
            covQual = res.covQual()
            fitStatus = res.status()
            nFit = nFit+1

            # Keep searching if fit not stable
            if (fitStatus or covQual!=3):
                while (fitStatus or covQual!=3) and nFit<20:
                    res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
                    covQual = res.covQual()
                    fitStatus = res.status()
                    nFit = nFit+1
            # Then we stop searching...

            # Run MINOS if required
            if fitStatus == 0 and covQual==3 and kMinos:
                fit_opts.append(r.RooFit.Minos(True))
                res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
            
            # Stop the timer
            timer.Stop()

            # Print and Store results
            # save to file
            if len(outname):
                self.SaveFitResults(res,outname+'.res',True)
                print("Fit results saved in %s.res\n\n" % outname)

            if not kSilent:
                print("Fit Result")
                res.Print("V")
                # Minuit Exit Status
                print("Fit status =", fitStatus)
                print("Minuit status =", res.covQual())

                # Fit Informations
                print("Number of Loops =", nFit)
                print("Real Time  =", timer.RealTime())
                print("CPU Time  =", timer.CpuTime())

            return res

        except Exception as e:
            # Cleanup in case of exception
            timer.Stop()
            if kSilent: 
                r.RooMsgService.instance().reset()
            raise e
        
        finally:
            # Always reset RooMsgService and clear optList if needed
            if kSilent: 
                r.RooMsgService.instance().reset()

    def Migrad(self, minuit):
        """Run migrad on the given minuit object

        Args:
            minuit (RooMinimizer): the minuit object to run migrad on

        Returns:
            (r.RooFitResult): the output of migrad
        """
        minuit.migrad()
        minuit.hesse()
        return minuit.save()

    def Fit(self, model, data,
            kChi=False, kExtended=None, kMinos=False,
            nthreads=1, range=0, poissonError=False,
            fname=None, kSilent=False):
        """
        A function to run fits using RooMinimizer. Likelihood by default.
        
        Args:
            model (RooAbsPdf): the model to fit
            data (RooAbsData): the data to fit
            kChi (bool, optional): whether to use chi-squared fit. Defaults to False.
            kExtended (bool, optional): True/False to force/disable the extended likelihood term; None lets RooFit decide
                (extended for extended pdfs). Defaults to None.
            kMinos (bool, optional): whether to run MINOS algorithm. Defaults to False.
            nthreads (int, optional): number of CPU threads (currently not used). Defaults to 1.
            range (int, optional): fit range (currently not used). Defaults to 0.
            poissonError (bool, optional): whether to use Poisson errors. Defaults to False.
            fname (str, optional): name for the fit function. Defaults to None.
            kSilent (bool, optional): whether to run in silent mode. Defaults to False.
            
        Raises:
            Exception: any exception that occurs during fitting
            
        Returns:
            RooFitResult: the result of the fit, or None if chi2 fit requested with wrong data type
        """
        
        timer = r.TStopwatch()
        fun = None
        m = None
        
        try:
            # Check if data is weighted
            kWeighted = data.isWeighted()
            if kWeighted: print('Data ',data.GetName(),' is weighted!')
            if poissonError: kWeighted = False
            if kWeighted and not isinstance(data, r.RooDataHist):
                warnings.warn("Fit() does not correct the parameter uncertainties for weighted data; "
                              "use fitToData/fitToDataAlt with SumW2Error for that", RuntimeWarning)

            # Create fit function. RooNLLVar/RooChi2Var were removed from recent ROOT
            # versions: createNLL/createChi2 exist in all of them.
            opts = [] if kExtended is None else [r.RooFit.Extended(kExtended)]
            if kSilent: opts.append(r.RooFit.PrintLevel(-1))
            if kChi:
                if type(data) != r.RooDataHist:
                    print('chi2 fit option is possible only with r.RooDataHist data sets')
                    return None
                fun = model.createChi2(data, *opts)
                if fname is not None: fun.SetName(fname)
            else:
                fun = model.createNLL(data, *opts)
            
            # Start timer
            timer.Start()
            
            # Setup minuit
            m = r.RooMinimizer(fun)
            if kSilent:
                print('Running fit in "Silent" mode')
                r.RooMsgService.instance().setGlobalKillBelow(r.RooFit.ERROR)
            
            # Run fit
            res = self.Migrad(m)
            
            # Check the status of the fit and perform again if needed
            goodFit = res.status() == 0 and res.covQual() == 3
            nFit = 1
            while not goodFit and nFit < 20:
                res = self.Migrad(m)
                goodFit = res.status() == 0 and res.covQual() == 3
                nFit = nFit + 1

            # Run the fit one more time to check stability
            res = self.Migrad(m)
            goodFit = res.status() == 0 and res.covQual() == 3
            nFit = nFit + 1

            # Keep searching if fit not stable
            if not goodFit:
                while not goodFit and nFit < 20:
                    res = self.Migrad(m)
                    goodFit = res.status() == 0 and res.covQual() == 3
                    nFit = nFit + 1
            # Then we stop searching...

            # Run MINOS if required
            if goodFit and kMinos:
                m.minos()
                res = m.save()

            # Stop the timer
            timer.Stop()

            if not kSilent:
                print("Fit Result")
                res.Print("V")
                # Minuit Exit Status
                print("Fit status =", res.status())
                print("CovQuality =", res.covQual())

                # Fit Informations
                print("Number of Loops =", nFit)
                print("Real Time  = {:.2f}s".format(timer.RealTime()))
                print("CPU Time   = {:.2f}s".format(timer.CpuTime()))

            return res

        except Exception as e:
            # Cleanup in case of exception
            timer.Stop()
            if kSilent:
                r.RooMsgService.instance().reset()
            raise e
        
        finally:
            # Always reset RooMsgService if it was modified
            if kSilent:
                r.RooMsgService.instance().reset()
            
            # Clean up objects to prevent memory leaks
            # Note: ROOT objects are managed by ROOT's memory management,
            # but we ensure proper cleanup of references

    def AddFitInfo(self, fname, res):
        """Add fit information to the fit results file

        Args:
            fname (str): the file name
            res (r.RooFitResult): the fit results object
        """
        with open(fname, 'a') as f:
            f.write("#-- Fit Info --#\n")
            #f.write("Iterations: "+str(nFit)+"\n")
            f.write("Fit Status: "+str(res.status())+"\n")
            f.write("CovQuality: "+str(res.covQual())+" (3 is Good)\n")
            f.write(f"EDM: {res.edm():.2e}\n")
        return

    def fitToDataAlt(self, model, data, outname="",
                    kNLL=True, kChi=False, kMinos=False, kExtended = None,
                    nthreads=1, range=None, poissonError = False, constraints=None,
                    kSilent=False, kAsymptotic=False ):
        """Fit the model to the data (alternative implementation with enhanced options)

        Args:
            model (RooAbsPdf): the model to fit
            data (RooDataSet): the data to fit
            outname (str, optional): the filename where to store the fit results. Defaults to "".
            kNLL (bool, optional): whether to use the negative log-likelihood for the fit. Defaults to True.
            kChi (bool, optional): whether to use the chi-squared for the fit. Defaults to False.
            kMinos (bool, optional): whether to use the MINOS algorithm for the fit. Defaults to False.
            kExtended (bool, optional): True/False to force/disable the extended likelihood term; None lets RooFit decide
                (extended for extended pdfs). Forcing False on an extended pdf gives meaningless errors. Defaults to None.
            nthreads (int, optional): number of CPU threads for parallel processing. Defaults to 1.
            range (str, optional): fit range specification. Defaults to None.
            poissonError (bool, optional): whether to use Poisson error handling. Defaults to False.
            constraints (RooArgSet, optional): constraints to apply during fitting. Defaults to empty RooArgSet.
            kSilent (bool, optional): whether to run the fit in silent mode. Defaults to False.
            kAsymptotic (bool, optional): whether to use asymptotic error calculation. Defaults to False.

        Raises:
            Exception: any exception that occurs during fitting

        Returns:
            RooFitResult: the result of the fit
        """

        if not(kNLL or kChi): return 0

        res = r.RooFitResult()
        timer = r.TStopwatch()
        fit_opts = None

        if constraints is None:
            constraints = r.RooArgSet()

        try:
            # Check if data is weighted
            kWeighted = data.isWeighted()
            if kWeighted: print('Data ',data.GetName(),' is weighted!')
            if poissonError: kWeighted = False

            # Timer
            timer.Start()

            # Define the fit variables
            fitStatus = -1

            # Minimization
            if kSilent:
                print('Running fit in "Silent" mode')
                r.RooMsgService.instance().setGlobalKillBelow(r.RooFit.ERROR)

            # Set error type and build options list as RooCmdArg sequence
            fit_opts = []
            if kWeighted: fit_opts.append(r.RooFit.AsymptoticError(True) if kAsymptotic else r.RooFit.SumW2Error(kWeighted))
            if kExtended is not None: fit_opts.append(r.RooFit.Extended(kExtended))
            fit_opts.append(r.RooFit.NumCPU(nthreads))
            fit_opts.append(r.RooFit.Constrain(constraints))
            fit_opts.append(r.RooFit.Save())
            if range is not None: fit_opts.append(r.RooFit.Range(range))
            if kSilent: fit_opts.append(r.RooFit.PrintLevel(-1))
            
            res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)

            # Check the status of the fit and perform again if needed
            fitStatus = res.status()
            nFit=1
            while fitStatus and nFit<20:
                res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
                fitStatus = res.status()
                nFit = nFit+1

            # run the fit one more time to check stability
            res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
            fitStatus = res.status()
            nFit = nFit+1

            # Keep searching if fit not stable
            if fitStatus:
                while fitStatus and nFit<20:
                    res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
                    fitStatus = res.status()
                    nFit = nFit+1
            # Then we stop searching...

            # Run MINOS if required
            if fitStatus == 0 and kMinos:
                fit_opts.append(r.RooFit.Minos(True))
                res = model.chi2FitTo(data, *fit_opts) if kChi else model.fitTo(data, *fit_opts)
            
            # Stop the timer
            timer.Stop()

            # Print and Store results
            # save to file
            if len(outname):
                self.SaveFitResults(res,outname+'.res',True)
                print("Fit results saved in %s.res\n\n" % outname)

            if not kSilent:
                print("Fit Result")
                res.Print("V")
                # Minuit Exit Status
                print("Fit status =", fitStatus)

                # Fit Informations
                print("Number of Loops =", nFit)
                print("Real Time  =", timer.RealTime())
                print("CPU Time  =", timer.CpuTime())

            return res

        except Exception as e:
            # Cleanup in case of exception
            timer.Stop()
            if kSilent: 
                r.RooMsgService.instance().reset()
            raise e
        
        finally:
            # Always reset RooMsgService and clear optionsList if needed
            if kSilent: 
                r.RooMsgService.instance().reset()
    

    def PlotResiduals2D(self, model, data, obsNames=None, cname='2Dresiduals', title='residuals2D',
                        tagLeft = '', tagRight = '', xbins=50, ybins=50,
                        residual='data', oversample=4, range=None):
        """Plot the fit residuals in a 2D histogram

        The model is converted to expected counts per bin: ``expectedEvents`` for an extended pdf
        (``sumEntries`` of the data in the window otherwise), distributed according to the pdf. The
        pdf is integrated over each bin by sampling it ``oversample`` times more finely on each axis
        (sampling at the bin centre only biases coarse binnings). Weighted data are supported.

        Two residual definitions are available (``N`` data, ``mu`` model counts in the bin):

        - ``'data'`` (default): $$\\frac{N-\\mu}{\\sigma_N}$$ with ``sigma_N`` the data error
          (``sqrt(N)``, or ``sqrt(sum w^2)`` for weighted data), set to 1 in empty bins. This is also the
          convention of the 1D pulls (:meth:`pull_array`), except that those use asymmetric Poisson errors.
          Its width is larger than 1 for low counts even when the model is right.
        - ``'pearson'``: $$\\frac{N-\\mu}{\\sqrt{\\mu\\,\\bar w}}$$ with ``w`` the mean weight
          (``sum w^2 / sum w``, 1 if unweighted). It is calibrated for a correct model and needs no
          special case for empty bins.

        Args:
            model (RooAbsPdf): the model used in the fit
            data (RooAbsData): the data used in the fit
            obsNames (list, optional): the list of observables to project (should be 2). Defaults to [].
            cname (str, optional): name of the r.TCanvas. Defaults to '2Dresiduals'.
            title (str, optional): title of the r.TCanvas. Defaults to 'residuals2D'.
            tagLeft (str, optional): text to be added on the top left of the canvas. Defaults to ''.
            tagRight (str, optional): text to be added on the top right of the canvas. Defaults to ''.
            xbins (int, optional): number of bins on the x axis. Defaults to 50.
            ybins (int, optional): number of bins on the y axis. Defaults to 50.
            residual (str, optional): ``'data'`` or ``'pearson'``. Defaults to ``'data'``.
            oversample (int, optional): sub-bins per bin and axis used to integrate the model. Defaults to 4.
            range (str, optional): name of a range defined on both observables (for example the range of
                the fit). Only that window is plotted, and the model is normalised to it. Defaults to the
                full range of the observables.

        Raises:
            ValueError: if ``residual`` is unknown, ``oversample`` is not a positive integer, or
                ``range`` is not defined on the observables.

        Returns:
            dict(canvas, extra): a canvas and a list of extra objects to be added to the canvas
        """
        if residual not in ('data', 'pearson'):
            raise ValueError(f"Unknown residual {residual!r}: use 'data' or 'pearson'")
        if int(oversample) != oversample or oversample < 1:
            raise ValueError('oversample must be a positive integer')
        oversample = int(oversample)
        # Check the number of variables
        if obsNames is None:
            obsNames = []
        if len(obsNames)!=2:
            print('Could not plot 2D residuals. The number of projection variables is not 2', obsNames)
            return 0

        # Check data has the observables
        obs = r.RooArgSet()
        obsList = r.RooArgList()
        dataObs = data.get()
        for name in obsNames:
            found = dataObs.find(name)
            # a missing object is a null proxy (not None) under cppyy
            if found is not None and found:
                obs.add(found)
                obsList.add(found)
        if len(obs)!=2:
            print('Could not plot 2D residuals. The number of projection variables found in dataset is not 2', obsNames)
            return 0

        # Window to plot: the full range of the observables, or a named range
        x, y = obs.find(obsNames[0]), obs.find(obsNames[1])
        if range is not None and not (x.hasRange(range) and y.hasRange(range)):
            raise ValueError(f"Range {range!r} is not defined on both observables {obsNames}")
        (xlo, xhi), (ylo, yhi) = [((v.getMin(range), v.getMax(range)) if range is not None
                                   else (v.getMin(), v.getMax())) for v in (x, y)]

        # Histogram of the data in the window (Sumw2: errors are sqrt(sum w^2), also for weighted data)
        hData = r.TH2D("hData_"+data.GetName(), "hData_"+data.GetName(), xbins, xlo, xhi, ybins, ylo, yhi)
        hData.SetDirectory(0)
        hData.Sumw2()
        data.fillHistogram(hData, obsList)
        nData = hData.Integral()
        # mean weight, sum(w^2) / sum(w): 1 for unweighted data
        sumw2 = sum(hData.GetBinError(ix, iy)**2
                    for ix in builtins.range(1, xbins+1) for iy in builtins.range(1, ybins+1))
        meanw = sumw2 / nData if nData > 0 else 1.

        # Model: pdf sampled on a grid `oversample` times finer, then summed back to the data binning
        hFine = r.TH2D("hFine_"+model.GetName(), "hFine_"+model.GetName(), xbins*oversample, xlo, xhi,
                       ybins*oversample, ylo, yhi)
        hFine.SetDirectory(0)
        model.fillHistogram(hFine, obsList, 1.)
        hModel = hFine.Rebin2D(oversample, oversample, "hModel_"+model.GetName()) if oversample > 1 else hFine
        hModel.SetDirectory(0)
        # scale to expected counts: expected events of an extended pdf, else the data in the window
        if model.canBeExtended():
            hModel.Scale(model.expectedEvents(obs))
        elif hModel.Integral() > 0:
            hModel.Scale(nData / hModel.Integral())

        # Build residuals histogram
        hRes = hData.Clone('hRes_'+cname)
        hRes.SetDirectory(0)
        hDist = r.TH1D('hDist_'+cname,'hDist_'+cname,21,-5,5)
        hDist.SetDirectory(0)
        hDist.GetXaxis().SetTitle('Residuals')
        for ix in builtins.range(1,xbins+1):
            for iy in builtins.range(1,ybins+1):
                diff = hData.GetBinContent(ix,iy) - hModel.GetBinContent(ix,iy)
                if residual == 'pearson':
                    mu = hModel.GetBinContent(ix,iy) * meanw
                    val = diff / math.sqrt(mu) if mu > 0 else 0.
                else:
                    err = 1 if hData.GetBinError(ix,iy) == 0 else hData.GetBinError(ix,iy)
                    val = diff / err
                hDist.Fill(val)
                hRes.SetBinContent( ix,iy, val )
                hRes.SetBinError(ix,iy,0)
        hRes.SetMaximum(5)
        hRes.SetMinimum(-5)

        lat = r.TLatex()
        lat.SetTextSize(0.06)
        lat.SetTextAlign(13)

        can = {'canvas': r.TCanvas(cname, title, 800, 400), 'extra':[]}
        can['canvas'].Divide(2)
        can['canvas'].cd(1)
        can['canvas'].GetPad(1).SetRightMargin(0.1)
        hRes.Draw('col4z')
        lat.DrawLatexNDC(0.2,0.95,tagLeft)
        lat.DrawLatexNDC(0.7,0.95,tagRight)
        can['canvas'].cd(2)
        hDist.Draw()
        lat.DrawLatexNDC(0.2,0.95,tagLeft)
        lat.DrawLatexNDC(0.75,0.95,tagRight)
        can['canvas'].Update()
        can['extra']+=[hRes, hDist, hData, hModel, lat]

        return can
    
    def DataHistFromNumpy(self, x_arr, observables):
        """Build a RooDataHist from numpy data (1D or multi-dimensional).

        Args:
            x_arr (array): Input data. Supported formats:
                - 1D array with shape (n_samples,)
                - 2D array with shape (n_samples, n_observables)
                - 2D array with shape (n_observables, n_samples) (auto-transposed)
            observables (RooRealVar, RooArgSet, RooArgList, list): observables used to define binning/ranges.

        Returns:
            RooDataHist: the RooDataHist object
        """
        # Normalise observables to a python list first
        if hasattr(observables, "InheritsFrom") and observables.InheritsFrom("RooAbsArg"):
            obs_list = [observables]
        else:
            obs_list = [obs for obs in observables]

        if len(obs_list) == 0:
            raise ValueError("observables cannot be empty")

        # Convert inputs to numpy and align shape to (n_samples, n_observables)
        arr = np.asarray(x_arr)
        ndim_obs = len(obs_list)

        if arr.ndim == 1:
            if ndim_obs != 1:
                raise ValueError(f"1D input is compatible only with 1 observable, got {ndim_obs}")
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if arr.shape[1] != ndim_obs:
                # Accept common transposed layout: (n_observables, n_samples)
                if arr.shape[0] == ndim_obs:
                    arr = arr.T
                else:
                    raise ValueError(
                        f"Input shape {arr.shape} is incompatible with {ndim_obs} observables. "
                        "Expected (n_samples, n_observables) or (n_observables, n_samples)."
                    )
        else:
            raise ValueError(f"x_arr must be 1D or 2D, got {arr.ndim}D")

        # Build bins/ranges from RooRealVar definitions
        bins = [obs.getBins() for obs in obs_list]
        ranges = [(obs.getMin(), obs.getMax()) for obs in obs_list]

        nphist, edges = np.histogramdd(arr, bins=bins, range=ranges)

        # Build a RooArgSet expected by RooDataHist.from_numpy
        obs_set = r.RooArgSet()
        for obs in obs_list:
            obs_set.add(obs)

        hist_ranges = [(edge[0], edge[-1]) for edge in edges]
        data = r.RooDataHist.from_numpy(nphist, obs_set, bins=bins, ranges=hist_ranges)
        return data
    
    def DatasetFromNumpy(self, x_arr, obs):
        """Build a RooDataSet from a numpy array

        Args:
            x_arr (array): the numpy array with the data
            obs (RooRealVar): the observable

        Returns:
            RooDataSet: the RooDataSet object
        """        
        data = r.RooDataSet.from_numpy({obs.GetName(): x_arr}, [obs])
        return data

    def CombineDatasets(self, name, title, variables, category, dsets):
        """Combine datasets for simultaneous fitting

        Args:
            name (str): name of the combined dataset
            title (str): description of the combined dataset
            variables (list): list of variables to include in the combined dataset
            category (RooCategory): the RooCategory object for associating the dataset to the model
            dsets (dict): a dictionary in the form {key: r.RooDataSet/RooDataHist} of the datasets to combine

        Returns:
            (RooDataSet/RooDataHist): the combined dataset
        """
        # check the datasets are all the same type
        dset_type = type(dsets[list(dsets.keys())[0]])
        if not all(type(dsets[key]) is dset_type for key in dsets.keys()):
            raise ValueError("All datasets must be of the same type")
        # crate a list with the variables to include in the combined dataset
        #vset = r.RooArgSet()
        vlist = r.RooArgList()
        for v in variables:
            #vset.add(v)
            vlist.add(v)
        # Build one dataset per key with the category column set to the key (Index/Import),
        # then merge them: RooDataSet.append / RooDataHist.add take whole datasets
        # (RooAbsData.add takes a single row, which is not what is needed here).
        is_dataset = 'RooDataSet' in str(type(dsets[list(dsets.keys())[0]]))
        data = None
        for key, args in dsets.items():
            kind = r.RooDataSet if is_dataset else r.RooDataHist
            part = kind(name+key, title+key, vlist, r.RooFit.Index(category), r.RooFit.Import(key, args))
            print('added', 'RooDataSet' if is_dataset else 'RooDataHist', name+key, ': (', key, ',', args, ')')
            if data is None:
                data = part
            elif is_dataset:
                data.append(part)
            else:
                data.add(part)
        data.SetName(name)
        data.SetTitle(title)
        return data

    def SaveFitResults(self, res, oname, verbose = False):
        """A function to save the fit results to a file in a human-readable table

        The table is a `RooFitResult::Print`-like summary. `resultsToDictionary`, `IsGoodFit`,
        `searchForFitProblems` and `FitAnalyser` read it too, but it has no parameter ranges, so
        the range checks are skipped. For files with ranges use `r.RooArgSet.writeToFile()`
        followed by `AddFitInfo`.

        Args:
            res (r.RooFitResult): the output of the fit
            oname (str): the name of the output file
            verbose (bool, optional): True if more detailed, False otherwise. Defaults to False.
        """
        covQualOutput = { -1  : "Unknown, matrix was externally provided",
                           0  : "Not calculated at all",
                           1  : "Approximation only, not accurate",
                           2  : "Full matrix, but forced positive-definite",
                           3  : "Full, accurate covariance matrix" }

        out = open(oname,'w')
        out.write('\n')
        out.write("\t  r.RooFitResult: minimized FCN value: %f, estimated distance to minimum: %f\n" \
                  "\t                covariance matrix quality: %s\n" % (res.minNll(), res.edm(), covQualOutput[res.covQual()]) )
        out.write("\t                Status : ")
        for icycle in range(res.numStatusHistory()):
            out.write("%s = %d " % (res.statusLabelHistory(icycle), res.statusCodeHistory(icycle) ))
        out.write("\n\n")

        if verbose:
          if res.constPars().getSize()>0:
            out.write("\t    Constant Parameter    Value     \n"+
                      "\t  --------------------  ------------\n")

          for i in range(res.constPars().getSize()):
            out.write("\t  "+"{:>20s}".format(res.constPars().at(i).GetName())+
                      "  "+"{:12s}".format("%12.4e" % res.constPars().at(i).getVal())+"\n")
          out.write("\n")

          # Has any parameter asymmetric errors?
          doAsymErr = False
          for i in range(res.floatParsFinal().getSize()):
            if res.floatParsFinal().at(i).hasAsymError():
              doAsymErr=True
              break

          if doAsymErr:
            out.write("\t    Floating Parameter  InitialValue    FinalValue (+HiError,-LoError)    GblCorr.\n"+
                      "\t  --------------------  ------------  ----------------------------------  --------\n")
          else:
            out.write("\t    Floating Parameter  InitialValue    FinalValue +/-  Error     GblCorr.\n"+
                      "\t  --------------------  ------------  --------------------------  --------\n")

          for i in range(res.floatParsFinal().getSize()):
            out.write("\t  "+"{:>20s}".format(res.floatParsFinal().at(i).GetName()))
            out.write("\t  "+"{:12s}".format("%12.4e" % res.floatParsInit().at(i).getVal())+
                      "\t  "+"{:12s}".format("%12.4e" % res.floatParsFinal().at(i).getVal()) )

            if res.floatParsFinal().at(i).hasAsymError():
                            out.write("{:21s}".format("+%8.2e, -%8.2e" % (res.floatParsFinal().at(i).getAsymErrorHi(), -1*res.floatParsFinal().at(i).getAsymErrorLo())))
            else:
              err = res.floatParsFinal().at(i).getError()
              out.write( ("        " if doAsymErr else "")+" +/- "+"{:9s}".format("%9.2e" % err))

            if res.globalCorr():
              out.write("  "+"{:8s}".format("%8.6f" % res.globalCorr(res.floatParsFinal().at(i).GetName())))
            else:
              out.write("  <none>")
            
            out.write("\n")  # Add newline after each parameter

          out.write("\n")

        else:
          out.write("\t    Floating Parameter    FinalValue +/-  Error   \n"+
                    "\t  --------------------  --------------------------\n")

          for i in range(res.floatParsFinal().getSize()):
            err = res.floatParsFinal().at(i).getError()
            out.write("\t  "+"{:>20s}".format(res.floatParsFinal().at(i).GetName())+
                      "  "+"{:12s}".format("%12.4e" % res.floatParsFinal().at(i).getVal())+
                      " +/- "+"{:9s}".format("%9.2e" % err)+"\n")

        out.write("\n")
        out.close()

    def FixVariables(self, ws, pdf, fix = True, verbose = True):
        """Fix or release all the parameters of a PDF in a RooWorkspace

        Args:
            ws (RooWorkspace): the workspace
            pdf (RooAbsPdf): the pdf to fix/release the parameters of
            fix (bool, optional): True to fix, False to release. Defaults to True.
        """
        # pars= ws.pdf(pdf).getVariables()
        pars= ws.pdf(pdf).getVariables()
        pars.Print()
        for par in pars:
            if par.GetName() == 'sample':
                continue
            ws.var(par.GetName()).setConstant(fix)
            if verbose: print('variable %s set to constant' % par)
        return

    def GetVarsList(self, ws, vlist):
        """Create a list of r.RooRealVariables from a RooWorkspace given a list of strings

        Args:
            ws (RooWorkspace): the workspace
            vlist (list): the list of variables

        Returns:
            (RooArgList): the list of r.RooRealVariables
        """
        alist = r.RooArgList()
        allvars = ws.allVars()
        for v in vlist:
            if not ws.var(v) in allvars: raise ValueError(f'Variable {v} not found in workspace')
            alist.add(ws.var(v))
        return alist

    def GetVarsSet(self, ws, vlist):
        """Create a set of r.RooRealVariables from a RooWorkspace given a list of strings

        Args:
            ws (RooWorkspace): the workspace
            vlist (list): the list of variables

        Returns:
            (RooArgSet): the set of r.RooRealVariables
        """
        alist = r.RooArgSet()
        allvars = ws.allVars()
        for v in vlist:
            if not ws.var(v) in allvars: raise ValueError(f'Variable {v} not found in workspace')
            alist.add(ws.var(v))
        return alist

    def SetVarsPrintDigits(self, ws, ndig):
        """Set the number of digits for the precision with which the variables are printed

        Args:
            ws (RooWorkspace): the workspace
            ndig (int): the number of digits
        """
        vlist = ws.allVars()
        it = vlist.createIterator()
        var = it.Next()
        while var:
            var.printSigDigits(ndig)
            var = it.Next()
        return
    

    def Sweights(self, ws, obs, data, model_name, pdfs = [''], nevs = [''], verbose=False):
        """Calculate s-weights

        Args:
            ws (RooWorkspace): RooFit Workspace
            obs (str, optional): Name of the observable in the workspace. Defaults to 'x'.
            data (str, optional): Name of the dataset in the workspace. Defaults to 'data'.
            model_name (str, optional): Name of the model in the workspace. Defaults to 'model'.
            pdfs (list, optional): Names of the probability density functions in the workspace to fix for the calculation. Defaults to [''].
            nevs (list, optional): Names of the yields in the workspace to use for the calculation. Defaults to [''].

        Returns:
            dict(tree, vars): A dictionary of trees and variables
        """
        for pdf in pdfs: 
             self.FixVariables(ws, pdf, True, verbose)
        ws.var(obs).setConstant(False)
        # Re fitting
        r.RooMsgService.instance().setSilentMode(True)
        try:
            self.fitToData(ws.pdf(model_name), data, kNLL=True, kChi=False, kSilent=True)
            # Make splot!
            splot = r.RooStats.SPlot("sData","An SPlot", data, ws.pdf(model_name), self.GetVarsList(ws, nevs) )
        finally:
            r.RooMsgService.instance().reset()
        # Declare a tree
        tVars = {}
        for nev in nevs: tVars['w_'+nev] = 'F'
        t = DefineTree(tVars, 'ntp_sweights', 'tree with s-weights')
        # Fill the tree
        for entry in range(0,data.numEntries()):
            Vars = data.get(entry)
            for nev in nevs:
                t['vars']['w_'+nev][0] = Vars.find(nev+'_sw').getVal()
            t['tree'].Fill()
        # Cleanup
        if splot:
            del splot
        return t

    def decodeResLine(self,line):
        """Given a line from the output of r.RooArgSet.writeToFile(), decode the line and return a dictionary of the variables

        Args:
            line (str): the line written to file

        Returns:
            (dict): a dictionary in the format `{'name': vname, 'val': value, 'err': err, 'attributes': attributes, 'range': vrng}`, 
            where `attributes` is a dictionary containing specific information on the variable (binning/unit/constant)
        """
        if not( '=' in line ): return None
        # split only on the first '=' (units/comments may contain '=')
        ll = line.split('=', 1)
        vname = ll[0].replace(' ','')
        # the part before the '// unit' comment holds value, error, flags and range
        body = ll[1].split('//', 1)[0]
        # variable range
        rreg = re.compile(r'L\((.*?)\)')
        rmatch = rreg.search(body)
        rfnd = rmatch.group() if rmatch is not None else ''
        vrng = [float(x) for x in rfnd.split('L(')[1].split(')')[0].split(' - ')] if rfnd!='' else None
        # the constant flag is a standalone 'C' token (not a 'C' inside a unit or name)
        attributes: dict[str, Any] = {'constant': re.search(r'(?<!\S)C(?!\S)', body) is not None}
        if '//' in ll[1]: attributes['unit'] = ll[1].split('// ', 1)[1].replace('[','').replace(']','').strip()
        if not( '+/-' in body ):
            lv = body.split(' ')
            while '' in lv: lv.remove('')
            value = float(lv[0])
            breg = re.compile(r'B\([0-9]*\)')
            bfnd = breg.search(body)
            if bfnd: attributes['bins'] = int(bfnd.group()[2:-1])
            return {'name': vname, 'val': value, 'attributes': attributes, 'range': vrng}
        else:
            lv = body.split('+/-')
            value = float(lv[0])
            num = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
            areg = re.compile(r'\(\s*' + num + r'\s*,\s*' + num + r'\s*\)')
            amatch = areg.search(lv[1])
            afnd = amatch.group() if amatch is not None else ''
            if len(afnd): # asymmetric errors
                errs = [float(x) for x in afnd.replace('(','').replace(')','').split(',')]
                return {'name': vname, 'val': value, 'err': errs, 'attributes': attributes, 'range': vrng}
            else:
                le = lv[1].split(' ')
                while '' in le: le.remove('')
                err = float(le[0])
                return {'name': vname, 'val': value, 'err': err, 'attributes': attributes, 'range': vrng}
        return None

    _COV_QUALITY_CODES = {"Unknown, matrix was externally provided": -1,
                          "Not calculated at all": 0,
                          "Approximation only, not accurate": 1,
                          "Full matrix, but forced positive-definite": 2,
                          "Full, accurate covariance matrix": 3}

    def _resultsTableToDictionary(self, resfile):
        """Decode a results file written by `SaveFitResults` (a `RooFitResult::Print`-like table)

        The table has no parameter ranges, so every `range` is `None` and the range checks
        of `searchForFitProblems` are skipped for these files. `FitStatus` is the status
        code of the first minimiser step in the status history (usually MINIMIZE or MIGRAD).

        Args:
            resfile (str): the name of the file written by `SaveFitResults`

        Returns:
            (dict): the same structure as `resultsToDictionary`
        """
        num = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
        res_dict = {'variables':{}, 'status':{}, 'constants':{}, 'observables':{}, 'blind': None}
        section = None
        with open(resfile, 'r') as f:
            for line in f:
                text = line.strip()
                if not text: continue
                m = re.search(r'estimated distance to minimum:\s*(' + num + ')', text)
                if m:
                    res_dict['status']['EDM'] = '%.2e' % float(m.group(1))
                    continue
                m = re.search(r'covariance matrix quality:\s*(.+)$', text)
                if m:
                    code = self._COV_QUALITY_CODES.get(m.group(1).strip())
                    if code is not None: res_dict['status']['CovQuality'] = str(code)
                    continue
                if text.startswith('Status :'):
                    steps = re.findall(r'(\w+)\s*=\s*(-?\d+)', text)
                    if steps: res_dict['status']['FitStatus'] = steps[0][1]
                    continue
                if text.startswith('Constant Parameter'): section = 'constants'; continue
                if text.startswith('Floating Parameter'): section = 'variables'; continue
                if text.startswith('---') or section is None: continue
                tokens = text.split()
                name = tokens[0]
                if section == 'constants':
                    try: value = float(tokens[1])
                    except (IndexError, ValueError): continue
                    res_dict['constants'][name] = {'name': name, 'val': value, 'range': None,
                                                   'attributes': {'constant': True}}
                    continue
                # floating row: [init] final then "+/- err" or "+hi, -lo", then global correlation
                m = re.match(r'(\S+)\s+(?:(' + num + r')\s+)?(' + num + r')\s*(?:\+/-\s*(' + num + r')|(\+' + num + r'),\s*(-' + num + r'))', text)
                if not m: continue
                value = float(m.group(3))
                if m.group(4) is not None: err = float(m.group(4))
                else: err = [float(m.group(6)), float(m.group(5))]
                res_dict['variables'][name] = {'name': name, 'val': value, 'err': err, 'range': None,
                                               'attributes': {'constant': False}}
        return res_dict

    def resultsToDictionary(self,resfile):
        """Decode a fit results file and return a dictionary of all the variables

        Two formats are understood and detected automatically:

        - the output of `r.RooArgSet.writeToFile()`, optionally followed by the
          `#-- Fit Info --#` block added by `AddFitInfo` (has parameter ranges);
        - the table written by `SaveFitResults` (and by `fitToData(..., outname=...)`),
          which has no ranges: every `range` is `None`, so range checks are skipped.

        Args:
            resfile (str): the name of the results file

        Returns:
            (dict): A dictionary in the format `{'variables':{}, 'status':{}, 'constants':{}, 'observables':{}, 'blind': None}`
        """
        with open(resfile, 'r') as f:
            head = f.read()
        if re.search(r'RooFitResult: minimized FCN value|^\s*Floating Parameter', head, re.M):
            return self._resultsTableToDictionary(resfile)
        res_dict= {'variables':{}, 'status':{}, 'constants':{}, 'observables':{}, 'blind': None}
        with open(resfile, 'r') as f:
            for line in f:
                if 'Fit Info' in line: continue
                ldec = self.decodeResLine(line)
                if ldec is None:
                    if ':' in line:
                        ll = line.split(':')
                        sname = ll[0].replace(' ','')
                        value = ll[1].split()[0]
                        if sname == 'BlindStr': res_dict['blind']=value
                        else: res_dict['status'].update({sname : value})
                    continue
                else:
                    if 'bins' in ldec['attributes'].keys():
                        res_dict['observables'].update({ldec['name']: ldec})
                    elif 'err' not in ldec.keys() and not ldec['attributes']['constant']:
                        res_dict['observables'].update({ldec['name']: ldec})
                    elif ldec['attributes']['constant']:
                        res_dict['constants'].update({ldec['name']: ldec})
                    else:
                        res_dict['variables'].update({ldec['name']: ldec})
        return res_dict

    def check_variable(self, vinfo, z=2., verbose=False):
        """Check whether a fitted variable is (too) close to the boundaries

        Args:
            vinfo (dict): Variable information
            z (float, optional): Multiplier for the error. Defaults to 2..
            verbose (bool, optional): If True, print detailed information. Defaults to False.

        Returns:
            int: A code indicating the status of the variable
        """        
        # nothing to check for variables without error or range (constants, observables)
        if 'err' not in vinfo or vinfo.get('range') is None:
            return 0
        err = vinfo['err']
        # asymmetric errors are stored as [low (negative), high]
        err_lo, err_hi = (abs(err[0]), abs(err[1])) if isinstance(err, (list, tuple)) else (abs(err), abs(err))
        width = vinfo['range'][1]-vinfo['range'][0]
        check_boundary = width > 0 and min([abs(vinfo['val']-vinfo['range'][i])/width for i in range(2)]) < 0.01
        range_with_error = (vinfo['val'] - z*err_lo, vinfo['val'] + z*err_hi)
        check_range = range_with_error[0] < vinfo['range'][0] or range_with_error[1] > vinfo['range'][1]
        code = check_boundary*1 + check_range*2
        if verbose:
            if code == 1:
                print(f"Variable {vinfo['name']} is close to the boundary of its range.")
            elif code == 2:
                print(f"Variable {vinfo['name']} may go outside its range.")
            elif code == 3:
                print(f"Variable {vinfo['name']} is close to the boundary and may go outside its range.")
        return code

    def testVariable(self, vinfo, verbose=False):
        """Test whether a variable is in the range of the allowed values

        Args:
            vinfo (dict): Variable info dictionary
            verbose (bool, optional): verbosity. Defaults to False.

        Returns:
            str: a message if the variable is out of range, otherwise ''
        """
        if not ('err' in vinfo.keys()) or not ('range' in vinfo.keys()) or vinfo['range'] is None: return ''
        if type(vinfo['err'])==list:
            if vinfo['val']-3.*abs(vinfo['err'][0]) < vinfo['range'][0] or vinfo['val']+3.*abs(vinfo['err'][1]) > vinfo['range'][1]:
                msg = f"{vinfo['name']} may go outside ranges ({vinfo['val']}+-({vinfo['err'][0]},{vinfo['err'][1]}) [{vinfo['range'][0]},{vinfo['range'][1]}])\n"
                if verbose: print(msg)
                return msg
        elif vinfo['val']-3.*vinfo['err'] < vinfo['range'][0] or vinfo['val']+3.*vinfo['err'] > vinfo['range'][1]:
            msg = '{} may go outside ranges ({}+-{} [{},{}])\n'.format(vinfo['name'],vinfo['val'],vinfo['err'],vinfo['range'][0],vinfo['range'][1])
            if verbose: print(msg)
            return msg
        return ''

    def testVariables(self,res_dict,verbose=False):
        """Checks if the variables are within the ranges

        Args:
            res_dict (dict): a dictionary with the results of the fit
            verbose (bool, optional): verbosity. Defaults to False.

        Returns:
            bool: True if all variables are within the ranges, False otherwise
        """
        alerts= ''
        for var in res_dict['variables'].keys():
            vinfo = res_dict['variables'][var]
            alerts+= self.testVariable(vinfo,verbose)
        is_good = len(alerts) == 0
        if not is_good and verbose:
            print(alerts)
        return is_good

    def IsGoodFit(self,resfile,verbose=False):
        """Check if the fit is good

        Args:
            resfile (str): the name of a fit results file (either format, see `resultsToDictionary`)
            verbose (bool, optional): verbosity. Defaults to False.

        Returns:
            (bool): True if the fit is good, False otherwise
        """
        if not os.path.exists(resfile): return False
        dd = self.resultsToDictionary(resfile)
        fit_status = dd['status'].get('FitStatus')
        cov_quality = dd['status'].get('CovQuality')
        # a file without fit information cannot be confirmed as a good fit
        is_good = (fit_status=='0') and (cov_quality=='3')
        if not is_good and verbose:
            if fit_status!='0':
                print('FitStatus is',fit_status)
            if cov_quality!='3':
                print('CovQuality is',cov_quality)
        return is_good

    def searchForFitProblems(self,resfile,verbose=False):
        """Searches for problems in the fit results file

        Args:
            resfile (str): the fit results file name
            verbose (bool, optional): verbosity. Defaults to False.

        Returns:
            bool: True if the fit is good, False otherwise
        """
        if not os.path.exists(resfile): return False
        if verbose: print('testing',resfile)
        rd = self.resultsToDictionary(resfile)
        is_good = self.testVariables(rd)
        is_good = is_good and self.IsGoodFit(resfile,verbose)
        if (not is_good) and verbose: print('problem in',resfile)
        return is_good

    # def compareResults(self, res1, res2,
    #                    cname='fitres_comparison', norm=True, ignore=None,
    #                    legend=None, latexNames=None):
    #     """Compare the results of two fits and plot the differences

    #     Args:
    #         res1 (str): the name of the file containing the output of r.RooArgSet.writeToFile() for the first fit
    #         res2 (str): the name of the file containing the output of r.RooArgSet.writeToFile() for the second fit
    #         cname (str, optional): the name of the output r.TCanvas. Defaults to 'fitres_comparison'.
    #         norm (bool, optional): True to plot differences with respect to average, False otherwise. Defaults to True.
    #         ignore (list, optional): list of variables to ignore. Defaults to None.
    #         legend (list, optional): list of names of the fit results for the legend. Defaults to None.
    #         latexNames (dict, optional): a dictionary with the names of the variables and their latex counterpart. Defaults to None.

    #     Returns:
    #         (dict(canvas, extra)): a canvas with the comparison and a list of extra objects to be added to the canvas
    #     """
    #     # load fit results to dictionary
    #     d1, d2 = self.resultsToDictionary(res1), self.resultsToDictionary(res2)
    #     # check if they are compatible
    #     if not CompatibleDicts(d1,d2):
    #         print('Fit results have a different structure and wont be compared.')
    #         return 0
    #     # get x values
    #     vnames = []
    #     x1, x1err, x2, x2err = array('d',[]),array('d',[]),array('d',[]),array('d',[])
    #     for k in d1['variables'].keys():
    #         if ignore is not None and d1['variables'][k]['name'] in ignore: continue
    #         vn = d1['variables'][k]['name']
    #         vnames += [latexNames[vn] if (latexNames is not None and vn in latexNames.keys()) else vn]
    #         a1, a2 = d1['variables'][k], d2['variables'][k]
    #         am = float(a1['val']+a2['val'])/2
    #         #print(a1['val'], am, a1['val']-am, type(a1['val']-am))
    #         x1.append(a1['val']-am)
    #         x2.append(a2['val']-am)
    #         x1err.append(a1['err'])
    #         x2err.append(a2['err'])
    #         if norm:
    #             x1[-1]=x1[-1]/am
    #             x2[-1]=x2[-1]/am
    #             x1err[-1]=x1err[-1]/am
    #             x2err[-1]=x2err[-1]/am
    #     # determinare x range
    #     xmin, xmax = 0,0
    #     for i in range(len(x1)):
    #         xmin = min(x1[i]-x1err[i],x2[i]-x2err[i],xmin)
    #         xmax = max(x1[i]+x1err[i],x2[i]+x2err[i],xmax)
    #     xmin = xmin-0.1*(xmax-xmin)
    #     xmax = xmax+0.1*(xmax-xmin)
    #     # create frame
    #     c = Canvas(cname, 600, 800)
    #     c['canvas'].SetLeftMargin(0.2)
    #     c['canvas'].SetRightMargin(0.05)
    #     c['canvas'].SetTopMargin(0.05)
    #     hf= c['canvas'].DrawFrame(xmin,0.,xmax,1.)
    #     hf.SetXTitle('Fit Results vs Average')
    #     hf.SetYTitle('')
    #     hf.GetYaxis().SetLabelSize(0)
    #     hf.GetYaxis().SetNdivisions(0)
    #     # set y values and add variable names
    #     lat = r.TLatex()
    #     lat.SetTextSize(0.04)
    #     lat.SetTextAlign(32)
    #     xlat = xmin-0.02*(xmax-xmin)
    #     y1, y2, ye = array('d',[]), array('d',[]), array('d',[])
    #     for i in range(len(x1)):
    #         dy = 1./(len(x1)+1)
    #         y1.append((i+1.1)*dy)
    #         y2.append((i+0.9)*dy)
    #         ye.append(0)
    #         lat.DrawLatex(xlat, (i+1)*dy, vnames[i])
    #     # add line at 0
    #     lz= r.TLine(0,0,0,1.)
    #     lz.SetLineStyle(r.kDashed)
    #     lz.Draw()
    #     # create graphs
    #     gr1 = r.TGraphErrors(len(x1),x1,y1,x1err,ye)
    #     gr2 = r.TGraphErrors(len(x2),x2,y2,x2err,ye)
    #     gr2.SetLineColor(r.kRed)
    #     gr2.SetMarkerColor(r.kRed)
    #     gr1.Draw('P')
    #     gr2.Draw('P')
    #     # draw labels
    #     if legend is not None and len(legend)==2:
    #         lat.SetTextAlign(13)
    #         lat.SetTextSize(0.06)
    #         lat.DrawLatex(xmin+0.02*(xmax-xmin),0.98,legend[0])
    #         lat.SetTextAlign(33)
    #         lat.SetTextColor(r.kRed)
    #         lat.DrawLatex(xmax-0.02*(xmax-xmin),0.98,legend[1])
    #     c['extra']+=[hf,gr1,gr2,lat,lz]
    #     c['canvas'].Update()
    #     return c

    def GetGraphVariables(self, vv, yoffset = 1., offsets=None, norm=False):
        """Obtain a r.TGraphErrors object with the variables in vv

        Args:
            vv (dict): Variables in the form of a dictionary with the following structure: {'name':{'val':value,'err':error}}
            yoffset (float, optional): The offset to draw the graph on y (useful when plotting multiple instances). Defaults to 1..
            offsets (dict, optional): Offsets to apply for a fair comparison. Structure {'name':offset}. Defaults to None.
            norm (bool, optional): Normalise the graph. Defaults to False.

        Returns:
            r.TGraphErrors: A r.TGraphErrors object with the variables in vv
        """
        x, xe = array('d',[]),array('d',[])
        for v in vv.keys():
            x.append(vv[v]['val'] if offsets is None else vv[v]['val']-offsets[v])
            xe.append(vv[v]['err'])
            if norm: 
                x[-1]=x[-1]/(x[-1] if offsets is None else offsets[v])
                xe[-1]=xe[-1]/(xe[-1] if offsets is None else offsets[v])
        y, ye = array('d',[]), array('d',[])
        for i in range(len(x)):
            dy = 1./(len(x)+1)
            y.append((i+yoffset)*dy)
            ye.append(0)
        gr = r.TGraphErrors(len(x),x,y,xe,ye)
        return gr

    # def CompareFitResults(self, file_names, cname='fit_results_comparison', subset_vars=None,
    #                     ignore=None, legend=None,colors=hu.colors,xtitle='Fit Results',latexNames=None):
    #     """Compare the results of the same fit stored in different files

    #     Args:
    #         file_names (list): file names with the fit results (as written by r.RooArgSet.WriteToFile)
    #         cname (str, optional): name of the output r.TCanvas. Defaults to 'fit_results_comparison'.
    #         subset_vars (list, optional): list of variables to plot. Defaults to None.
    #         ignore (list, optional): list of variables to ignore. Defaults to None.
    #         legend (list, optional): legend labels. Defaults to None.
    #         colors (list, optional): user-defined colors. Defaults to hu.colors.
    #         xtitle (str, optional): x axis title. Defaults to 'Fit Results'.
    #         latexNames (dict, optional): dictionary of latex names for each variable. Defaults to None.

    #     Returns:
    #         dict(canvas, extra): a canvas and a list of extra objects to be added to the canvas
    #     """
    #     # decode results to dictionaries
    #     results = [self.resultsToDictionary(f) for f in file_names]
    #     # check if they are compatible
    #     for i in range(len(results)-2):
    #         if not CompatibleDicts(results[i],results[-1]):
    #             print('Fit results have a different structure and wont be compared.')
    #             return 0
    #     # get variables' names
    #     varList = []
    #     for v in results[0]['variables'].keys(): 
    #         if ignore is not None and results[0]['variables'][v]['name'] in ignore: continue
    #         if subset_vars is not None and v not in subset_vars: continue
    #         varList += [v]
    #     vnames = []
    #     for v in varList: 
    #         vn = results[0]['variables'][v]['name']
    #         vnames += [latexNames[vn] if (latexNames is not None and vn in latexNames.keys()) else vn]
    #     # get means of the variables
    #     means = {}
    #     for v in varList: 
    #         means[v] = np.mean([r['variables'][v]['val'] for r in results])
    #     # get the graphs
    #     graphs = [self.GetGraphVariables(dict(filter(lambda x: x[0] in varList, results[i]['variables'].items())),
    #                                      yoffset=1.+(2*i-len(results)+1)*0.05, offsets=means) for i in range(len(results))]
    #     xmin, xmax = hu.FindGraphsMinX(graphs), hu.FindGraphsMaxX(graphs)
    #     xmin, xmax = xmin-0.1*(xmax-xmin), xmax+0.1*(xmax-xmin)
    #     nvars = len(varList)
    #     # create frame
    #     c = Canvas(cname, 600, 800)
    #     c['canvas'].SetLeftMargin(0.2)
    #     c['canvas'].SetRightMargin(0.05)
    #     c['canvas'].SetTopMargin(0.07)
    #     hf= c['canvas'].DrawFrame(xmin,0.,xmax,1.)
    #     hf.SetXTitle(xtitle)
    #     hf.SetYTitle('')
    #     hf.GetYaxis().SetLabelSize(0)
    #     hf.GetYaxis().SetNdivisions(0)
    #     # Add variable names
    #     lat = r.TLatex()
    #     lat.SetTextSize(0.04)
    #     lat.SetTextAlign(32)
    #     xlat = xmin-0.02*(xmax-xmin)
    #     for i in range(nvars):
    #         dy = 1./(nvars+1)
    #         lat.DrawLatex(xlat, (i+1)*dy, vnames[i])
    #     # add line at 0
    #     lz= r.TLine(0,0,0,1.)
    #     lz.SetLineStyle(r.kDashed)
    #     lz.Draw()
    #     # create graphs
    #     for i in range(len(graphs)): 
    #         graphs[i].SetLineColor(colors[i])
    #         graphs[i].SetMarkerColor(colors[i])
    #         graphs[i].Draw('P')
    #     # draw legend
    #     leg = r.TLegend(0.2,0.93,0.95,0.99)
    #     if legend is not None:
    #         leg.SetNColumns(len(legend) if len(legend)<5 else 5)
    #         for i in range(len(legend)):
    #             leg.AddEntry(graphs[i],legend[i],'lp')
    #         leg.Draw()
    #     c['extra']+=graphs+[hf,lat,lz,leg]
    #     c['canvas'].Update()
    #     return c

    def safe_read_roofit_vars(self, ws, primary_file, fallback_file=None):
        """Try loading RooFit variables from one or two candidate files.

        If ``RooArgSet.readFromFile`` fails, fall back to parsing the file in python
        (see :meth:`resultsToDictionary`), which may be less robust to format changes.

        Args:
            ws (RooWorkspace): the workspace whose variables are updated.
            primary_file (str): the first file to try.
            fallback_file (str, optional): a second file to try if the first is missing or unreadable.

        Returns:
            str | None: the file path used on success, otherwise None.
        """
        candidates = [primary_file]
        if fallback_file is not None and fallback_file != primary_file:
            candidates.append(fallback_file)

        for file_name in candidates:
            if not os.path.exists(file_name):
                continue
            try:
                ws.allVars().readFromFile(file_name)
                return file_name
            except Exception as exc:
                print(f"WARNING: could not read RooFit params from {file_name}: {exc}")
                print('Falling back to python parsing of the file, which may be less robust to changes in the format of the output.')
                dres = self.resultsToDictionary(file_name)
                import cppyy

                for section in ('variables', 'observables'):
                    for vname, vinfo in dres.get(section, {}).items():
                        if ws.var(vname) == cppyy.nullptr:
                            print(f"WARNING: Variable {vname} from {file_name} not found in workspace.")
                            continue
                        if 'err' in vinfo.keys():
                            if type(vinfo['err']) == float:
                                ws.var(vname).setError(vinfo['err'])
                            elif type(vinfo['err']) == list and len(vinfo['err']) == 2:
                                ws.var(vname).setAsymError(vinfo['err'][0], vinfo['err'][1])
                            else:
                                print(f"WARNING: Unrecognized error format for variable {vname}: {vinfo['err']}")
                                ws.var(vname).setError(max(vinfo['err']))
                        if vinfo['range'] is None:
                            lo, hi = 0, 1
                            if 'err' in vinfo.keys():
                                lo = vinfo['val'] - 5 * vinfo['err'] if type(vinfo['err']) == float else vinfo['val'] - 5 * max(vinfo['err'])
                                hi = vinfo['val'] + 5 * vinfo['err'] if type(vinfo['err']) == float else vinfo['val'] + 5 * max(vinfo['err'])
                                ws.var(vname).setRange(lo, hi)
                        else:
                            ws.var(vname).setRange(vinfo['range'][0], vinfo['range'][1])
                        ws.var(vname).setVal(vinfo['val'])
                        ws.var(vname).setConstant(vinfo['attributes']['constant'])
                        if 'unit' in vinfo['attributes'].keys():
                            ws.var(vname).setUnit(vinfo['attributes']['unit'])
                        if 'bins' in vinfo['attributes'].keys():
                            ws.var(vname).setBins(vinfo['attributes']['bins'])
        return None

    def GetWorkspaceFromFile(self, ws_name, file_name):
        """Get workspace from file

        Args:
            ws_name (str): the name of the workspace
            file_name (str): the name of the file

        Returns:
            (RooWorkspace): the RooWorkspace
        """
        f = r.TFile.Open(file_name)
        if not f or f.IsZombie():
            raise OSError(f'Could not open file {file_name}')
        ws = f.Get(ws_name)
        # a missing object comes back as a null proxy (not None) under cppyy
        if ws is None or not ws:
            f.Close()
            raise ValueError(f'Workspace {ws_name} not found in {file_name}')
        return ws

    # Non-breaking snake_case aliases for public API.
    get_residuals = getResiduals
    plot_fit_and_residuals = plotFitAndResiduals
    plot_fit_and_residuals_pad = plotFitAndResidualsPad
    plot_fit_and_residuals_mpl = plotFitAndResidualsMPL
    get_legend = getLegend
    get_integrals_and_events = getIntegralsAndEvents
    get_integral = getIntegral
    get_integrals_and_events_bis = getIntegralsAndEventsBis
    get_significance = getSignificance
    get_purity = getPurity
    fit_to_data = fitToData
    migrad = Migrad
    fit = Fit
    add_fit_info = AddFitInfo
    fit_to_data_alt = fitToDataAlt
    plot_residuals_2d = PlotResiduals2D
    data_hist_from_numpy = DataHistFromNumpy
    dataset_from_numpy = DatasetFromNumpy
    combine_datasets = CombineDatasets
    save_fit_results = SaveFitResults
    fix_variables = FixVariables
    get_vars_list = GetVarsList
    get_vars_set = GetVarsSet
    set_vars_print_digits = SetVarsPrintDigits
    decode_res_line = decodeResLine
    results_to_dictionary = resultsToDictionary
    test_variable = testVariable
    test_variables = testVariables
    is_good_fit = IsGoodFit
    search_for_fit_problems = searchForFitProblems
    get_graph_variables = GetGraphVariables
    get_workspace_from_file = GetWorkspaceFromFile


from .fit_analysis import FitAnalyser  # noqa: E402,F401  (moved; re-exported)
