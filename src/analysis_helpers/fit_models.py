"""RooFit model builders (``WS`` helper and ``FitModels``).

Re-exported from :mod:`analysis_helpers.fit` for backward compatibility.
"""
from ._root_import import import_root_with_proxy
r, _HAS_ROOT = import_root_with_proxy()


def WS(ws, obj, opts=None):
    """A RooWorkspace helper for python

    Args:
        ws (ROOT.RooWorkspace): The RooWorkspace to import the object into
        obj (ROOT.TObject): The ROOT object to import
        opts (list, optional): options. Defaults to [r.RooFit.RecycleConflictNodes()].

    Raises:
        TypeError: The object is not of the same class as the one in the workspace

    Returns:
        ROOT.TObject: The object added to the workspace
    """
    if opts is None:
        opts = [r.RooFit.RecycleConflictNodes()]

    name = obj.GetName()
    wsobj = ws.obj(name)
    if obj.InheritsFrom('RooAbsArg') or obj.InheritsFrom('RooAbsData'):
        if not wsobj:
            if len(opts) > 0:
                ws.__getattribute__('import')(obj, *opts)
            else:
                ws.__getattribute__('import')(obj)
            wsobj = ws.obj(name)
        else:
            if wsobj.Class() != obj.Class():
                wsobj.Print()
                obj.Print()
                raise TypeError()
    else:
        if not wsobj:
            ws.__getattribute__('import')(obj, name)
            wsobj = ws.obj(name)
        else:
            if wsobj.Class() != obj.Class():
                raise TypeError()
    return wsobj


# snake_case alias for the legacy RooWorkspace helper
add_to_workspace = WS


class FitModels:
    """This class contains a few RooFit models of general use

    Returns:
        class: An object to control the functions
    """
    def __init__(self, _name='FitModels'):
        """Initialise the model builder.

        Args:
            _name (str, optional): a name for this instance. Defaults to ``'FitModels'``.
        """
        self.name = _name
        return


    def SimpleWorkspace(self, obsname='x', xmin=-10, xmax=10, title=None, unit=''):
        """Creates a simple workspace

        Args:
            obsname (str, optional): the observable name. Defaults to 'x'.
            xmin (float, optional): the minimum value of the observable
            xmax (float, optional): the maximum value of the observable
            title (str, optional): the title of the observable. Defaults to None.
            unit (str, optional): the unit of the observable. Defaults to ''.

        Returns:
            RooWorkspace: a RooWorkspace with the created observable
        """
        ws = r.RooWorkspace('ws','ws')
        WS(ws, r.RooRealVar(obsname, obsname if title is None else title,
                            xmin, xmax, unit))
        return ws


    def GetObservable(self, ws, obsname):
        """Retrieve the observable from the workspace

        Args:
            ws (RooWorkspace): The workspace
            obsname (str): observable name

        Returns:
            r.RooRealVar: the observable variable
        """
        x = ws.var(obsname)
        # a missing object comes back as a null proxy (not None) under cppyy
        if x is None or not x:
            raise ValueError(f'Observable {obsname} not found in workspace')
        return x


    def Gaussian(self, ws, name, obsname):
        """Add a gaussian PDF to the workspace and returns it

        Args:
            ws (RooWorkspace): the workspace
            name (str): name of the gaussian PDF
            obsname (str): name of the observable

        Returns:
            RooGaussian: the Gaussian PDF
        """
        # A model of a Gaussian
        x = self.GetObservable(ws,obsname)
        xmin, xmax = x.getMin(), x.getMax()
        mean = 0.5*(xmin+xmax)
        unit = x.getUnit()
        # G1
        m = WS(ws, r.RooRealVar(name+'_m','#mu_{{1}} ({})'.format(name),mean,xmin,xmax,unit))
        s = WS(ws, r.RooRealVar(name+'_s','#sigma_{{1}} ({})'.format(name),0.1*(xmax-xmin),0,xmax-xmin,unit))
        g = WS(ws, r.RooGaussian(name+'_gau','G ({})'.format(name),x,m,s))
        return g


    def TwoGaussians(self, ws, name, obsname):
        """A PDF made of two gaussians

        Args:
            ws (RooWorkspace): the workspace
            name (str): name of the gaussian PDF
            obsname (str): name of the observable

        Returns:
            RooAddPdf: the two Gaussian PDF
        """
        # A model sum of 2 Gaussians
        x = self.GetObservable(ws,obsname)
        xmin, xmax = x.getMin(), x.getMax()
        mean = 0.5*(xmin+xmax)
        unit = x.getUnit()
        # G1
        m1 = WS(ws, r.RooRealVar(name+'_m1','#mu_{{1}} ({})'.format(name),mean,xmin,xmax,unit))
        s1 = WS(ws, r.RooRealVar(name+'_s1','#sigma_{{1}} ({})'.format(name),0.1*(xmax-xmin),0,xmax-xmin,unit))
        g1 = WS(ws, r.RooGaussian(name+'_g1','G_{{1}} ({})'.format(name),x,m1,s1))
        # G2
        dm2= WS(ws, r.RooRealVar(name+'_dm2','#mu_{{2}}-#mu_{{1}} ({})'.format(name),xmin-mean,xmax-mean,unit))
        m2 = WS(ws, r.RooFormulaVar(name+'_m2','@0+@1',r.RooArgList(m1,dm2)))
        rs2= WS(ws, r.RooRealVar(name+'_rs2','#sigma_{{2}}/#sigma_{{1}} ({})'.format(name),1,0,10))
        s2 = WS(ws, r.RooFormulaVar(name+'_s2','@0*@1',r.RooArgList(rs2,s1)))
        g2 = WS(ws, r.RooGaussian(name+'_g2','G_{{2}} ({})'.format(name),x,m2,s2))
        # Sum gaussians
        f1 = WS(ws, r.RooRealVar(name+'_fg1','f_{{g1}} ({})'.format(name),0.9,0,1))
        g12= WS(ws, r.RooAddPdf(name+'_g12','g_{{12}} ({})'.format(name),g1,g2,f1))
        return g12


    def ThreeGaussians(self, ws, name, obsname):
        """A PDF made of three gaussians

        Args:
            ws (RooWorkspace): the workspace
            name (str): name of the gaussian PDF
            obsname (str): name of the observable

        Returns:
            RooAddPdf: the three Gaussian PDF
        """
        # A model sum of 3 Gaussians
        x = self.GetObservable(ws,obsname)
        xmin, xmax = x.getMin(), x.getMax()
        mean = 0.5*(xmin+xmax)
        unit = x.getUnit()
        # G1
        m1 = WS(ws, r.RooRealVar(name+'_m1','#mu_{{1}} ({})'.format(name),mean,xmin,xmax,unit))
        s1 = WS(ws, r.RooRealVar(name+'_s1','#sigma_{{1}} ({})'.format(name),0.1*(xmax-xmin),0,xmax-xmin,unit))
        g1 = WS(ws, r.RooGaussian(name+'_g1','G_{{1}} ({})'.format(name),x,m1,s1))
        # G2
        dm2= WS(ws, r.RooRealVar(name+'_dm2','#mu_{{2}}-#mu_{{1}} ({})'.format(name),xmin-mean,xmax-mean,unit))
        m2 = WS(ws, r.RooFormulaVar(name+'_m2','@0+@1',r.RooArgList(m1,dm2)))
        rs2= WS(ws, r.RooRealVar(name+'_rs2','#sigma_{{2}}/#sigma_{{1}} ({})'.format(name),1,0,10))
        s2 = WS(ws, r.RooFormulaVar(name+'_s2','@0*@1',r.RooArgList(rs2,s1)))
        g2 = WS(ws, r.RooGaussian(name+'_g2','G_{{2}} ({})'.format(name),x,m2,s2))
        # G3
        dm3= WS(ws, r.RooRealVar(name+'_dm3','#mu_{{3}}-#mu_{{1}} ({})'.format(name),xmin-mean,xmax-mean,unit))
        m3 = WS(ws, r.RooFormulaVar(name+'_m3','@0+@1',r.RooArgList(m1,dm3)))
        rs3= WS(ws, r.RooRealVar(name+'_rs3','#sigma_{{3}}/#sigma_{{1}} ({})'.format(name),1,0,10))
        s3 = WS(ws, r.RooFormulaVar(name+'_s3','@0*@1',r.RooArgList(rs3,s1)))
        g3 = WS(ws, r.RooGaussian(name+'_g3','G_{{3}} ({})'.format(name),x,m3,s3))
        # Sum gaussians
        f1 = WS(ws, r.RooRealVar(name+'_fg1','f_{{g1}} ({})'.format(name),0.9,0,1))
        f2 = WS(ws, r.RooRealVar(name+'_fg2','f_{{g2}} ({})'.format(name),0.9,0,1))
        g23= WS(ws, r.RooAddPdf(name+'_g23','g_{{23}} ({})'.format(name),g2,g3,f2))
        g123=WS(ws, r.RooAddPdf(name+'_g123','g_{{123}} ({})'.format(name),g1,g23,f1))
        return g123


    def Johnson(self, ws, name, obsname):
        """A Johnson PDF

        Args:
            ws (RooWorkspace): the workspace
            name (str): name of the gaussian PDF
            obsname (str): name of the observable

        Returns:
            RooJohnson: the Johnson PDF
        """
        # A model of a JohnsonSU
        x = self.GetObservable(ws,obsname)
        xmin, xmax = x.getMin(), x.getMax()
        mean = 0.5*(xmin+xmax)
        unit = x.getUnit()
        m  = WS(ws, r.RooRealVar(name+'_mJsu','#mu_{{JSU}} ({})'.format(name),mean,xmin,xmax,unit))
        s  = WS(ws, r.RooRealVar(name+'_sJsu','#sigma_{{JSU}} ({})'.format(name),0.1*(xmax-xmin),0,xmax-xmin,unit))
        gamma = WS(ws, r.RooRealVar(name+'_gammaJsu','#nu_{{JSU}} ({})'.format(name),-1,+1))
        delta= WS(ws, r.RooRealVar(name+'_deltaJsu','#tau_{{JSU}} ({})'.format(name),0,5))
        jsu= WS(ws, r.RooJohnson(name+'_jsu','J_{{SU}} ({})'.format(name),x,m,s,gamma,delta))
        return jsu
    

    def JohnsonPlusGaussian(self, ws, name, obsname):
        """A PDF made of a Johnson and a Gaussian

        Args:
            ws (RooWorkspace): the workspace
            name (str): name of the gaussian PDF
            obsname (str): name of the observable

        Returns:
            RooAddPdf: the Jonhnson + Gaussian PDF
        """
        # A model sum of 2 Gaussians
        x = self.GetObservable(ws,obsname)
        xmin, xmax = x.getMin(), x.getMax()
        mean = 0.5*(xmin+xmax)
        unit = x.getUnit()
        # G1
        m1 = WS(ws, r.RooRealVar(name+'_m1','#mu_{{1}} ({})'.format(name),mean,xmin,xmax,unit))
        s1 = WS(ws, r.RooRealVar(name+'_s1','#sigma_{{1}} ({})'.format(name),0.1*(xmax-xmin),0,xmax-xmin,unit))
        g1 = WS(ws, r.RooGaussian(name+'_g1','G_{{1}} ({})'.format(name),x,m1,s1))
        # JSU
        dm2= WS(ws, r.RooRealVar(name+'_dm','#mu_{{JSU}}-#mu_{{1}} ({})'.format(name),xmin-mean,xmax-mean,unit))
        m2 = WS(ws, r.RooFormulaVar(name+'_mJsu','@0+@1',r.RooArgList(m1,dm2)))
        rs2= WS(ws, r.RooRealVar(name+'_rs2','#sigma_{{JSU}}/#sigma_{{1}} ({})'.format(name),1,0,10))
        s2 = WS(ws, r.RooFormulaVar(name+'_s2','@0*@1',r.RooArgList(rs2,s1)))
        gamma = WS(ws, r.RooRealVar(name+'_gammaJsu','#gamma_{{JSU}} ({})'.format(name),-1,+1))
        delta = WS(ws, r.RooRealVar(name+'_deltaJsu','#delta_{{JSU}} ({})'.format(name),0,5))
        jsu= WS(ws, r.RooJohnson(name+'_jsu','J_{{SU}} ({})'.format(name),x,m2,s2,gamma,delta))
        # Sum PDFs
        f1 = WS(ws, r.RooRealVar(name+'_fg1','f_{{g1}} ({})'.format(name),0.9,0,1))
        g1_jsu= WS(ws, r.RooAddPdf(name+'_g1_jsu','g_{{1}} + J_{{SU}} ({})'.format(name),g1,jsu,f1))
        return g1_jsu


    def DmSignal(self, ws, name, obsname, sig_type=0):
        """Define a fit model with different layers of complexity
            sig_type== 0 : base line, JSU + G1 + G2
                       1 : simpler, JSU + G1
                       2 : simplest, JSU
                       3 : complex, JSU + G1 + G2 + G3
                       4 : classic, G1 + G2
                       5 : classic complex, G1 + G2 + G3
                       6 : Johnson + 1 Gaussian low correlations
                
        Args:
            ws (RooWorkspace): the workspace
            name (str): the name of the signal pdf
            obsname (str): the observable name
            sig_type (int, optional): the model choice. Defaults to 0.

        Returns:
            RooAbsPdf: The resulting PDF
        """
        sig_pdf = None
        if sig_type<4:
            # Core: 1 Johnson
            jsu= self.Johnson(ws, name, obsname)
            if sig_type==1:
                # Add 1 gaussian
                fjsu = WS(ws, r.RooRealVar(name+'_fjsu','f_{{JSU}} ({})'.format(name),0.8,0,1))
                sig_pdf = WS(ws, r.RooAddPdf(name+'_sig','sig ({})'.format(name),jsu,self.Gaussian(ws, name, obsname),fjsu))
            elif sig_type==2:
                sig_pdf = jsu
            elif sig_type==3:
                # Add 3 gaussians
                fjsu = WS(ws, r.RooRealVar(name+'_fjsu','f_{{JSU}} ({})'.format(name),0.8,0,1))
                sig_pdf = WS(ws, r.RooAddPdf(name+'_sig','sig ({})'.format(name),jsu,self.ThreeGaussians(ws, name, obsname),fjsu))
            else:
                # default: JSU+2 Gaussians
                fjsu = WS(ws, r.RooRealVar(name+'_fjsu','f_{{JSU}} ({})'.format(name),0.8,0,1))
                sig_pdf = WS(ws, r.RooAddPdf(name+'_sig','sig ({})'.format(name),jsu,self.TwoGaussians(ws, name, obsname),fjsu))
        if sig_type==4:
            sig_pdf = self.TwoGaussians(ws, name, obsname)
        if sig_type==5:
            sig_pdf = self.ThreeGaussians(ws, name, obsname)
        if sig_type==6:
            sig_pdf = self.JohnsonPlusGaussian(ws, name, obsname)
        if sig_pdf is None:
            raise ValueError('Cannot define the signal pdf, please choose a valid value in (0-6)')
        sig_pdf.SetName(name+'_sig')
        return sig_pdf


    def DmBackground(self, ws, name, obsname, xth=None, bkg_type=0):
        """Define a fit model with different layers of complexity
            bkg_type == 0 : RooThresholdDAcp
                        1 : RooThreshold
                        2 : RooDstD0BG

        Args:
            ws (RooWorkspace): the workspace
            name (str): the name of the signal pdf
            obsname (str): the observable name
            xth (float, optional): the threshold value. Defaults to None.
            bkg_type (int, optional): the background model choice. Defaults to 0.

        Returns:
            RooAbsPdf: the background model
        """
        x = self.GetObservable(ws,obsname)
        unit = x.getUnit()
        if xth is None: xth = x.getMin()

        # Background - threshold function
        th = WS(ws, r.RooRealVar(name+'_th','th ({})'.format(name),xth,unit))
        bkg_pdf = None
        a = WS(ws, r.RooRealVar(name+'_a','a ({})'.format(name),0.6,0,3.))
        a.setError(0.1)
        if bkg_type==1:
            try:
                r.RooThreshold
            except AttributeError:
                raise ValueError('Could not find RooThreshold, please check your ROOT version or install the necessary RooFit extensions')
            a.setVal(2) 
            a.setMin(-10)
            a.setMax(10)
            bkg_pdf = WS(ws, r.RooThreshold(name+'_bkg','bkg ({})'.format(name),x,th,a) )
        elif bkg_type==2:
            a.setVal(0.029050); a.setMin(-10); a.setMax(10);
            b = WS(ws, r.RooRealVar(name+'_b','b ({})'.format(name),2.3769,-10,10))
            b.setError(0.03)
            c = WS(ws, r.RooRealVar(name+'_c','c ({})'.format(name),0,-10,10))
            c.setError(0.03)
            bkg_pdf = WS(ws, r.RooDstD0BG(name+'_bkg','bkg ({})'.format(name),x,th,c,a,b))
        else:
            try:
                r.RooThresholdDAcp
            except AttributeError:
                raise ValueError('Could not find RooThresholdDAcp, please check your ROOT version or install the necessary RooFit extensions')
            b = WS(ws, r.RooRealVar(name+'_b','b ({})'.format(name),0.06,0,0.1))
            b.setError(0.03)
            bkg_pdf = WS(ws, r.RooThresholdDAcp(name+'_bkg','bkg ({})'.format(name),x,th,a,b))
        if bkg_pdf is None:
            print('Cannot define the background pdf, please check your options')
            return None
        return bkg_pdf


    def DmModel(self, ws, name, obsname, xth=None, mtype=0, nevs=0):
        """Define a fit model with different layers of complexity
         mtype== 0 : base line, JSU + G1 + G2
                 1 : simpler, JSU + G1
                 2 : simplest, JSU
                 3 : complex, JSU + G1 + G2 + G3
                 4 : classic, G1 + G2
                 5 : classic complex, G1 + G2 + G3
                 6 : Johnson + 1 Gaussian low correlations
          mtype+ 0 : RooThresholdDAcp
          mtype+10 : RooThreshold
          mtype+20 : RooDstD0BG

        Args:
            ws (RooWorkspace): the workspace
            name (str): the name of the signal pdf
            obsname (str): the observable name
            xth (float, optional): the threshold value. Defaults to None.
            mtype (int, optional): the model choice. Defaults to 0.
            nevs (int, optional): number of events of the extended model. Defaults to 0.

        Returns:
            RooAbsPdf: the signal+background model
        """
        x = self.GetObservable(ws,obsname)
        if xth is None: xth = x.getMin()

        sig_type = mtype%10
        sig_pdf = self.DmSignal(ws, name, obsname, sig_type)

        bkg_type = int(mtype/10)
        bkg_pdf = self.DmBackground(ws, name, obsname, xth, bkg_type)

        if nevs != 0:
            # create an extended model
            ns = WS(ws, r.RooRealVar(name+'_nsig','nsig ({})'.format(name),0.5*nevs,0,nevs))
            ns.setError(0.05*nevs)
            nb = WS(ws, r.RooRealVar(name+'_nbkg','nbkg ({})'.format(name),0.5*nevs,0,nevs))
            nb.setError(0.05*nevs)
            return WS(ws, r.RooAddPdf(name+'_model','model ({})'.format(name), r.RooArgList(sig_pdf,bkg_pdf),r.RooArgList(ns,nb)))
        else:
            fsig = WS(ws, r.RooRealVar(name+'_fsig','f_{{sig}} ({})'.format(name),0.5,0,1))
            return WS(ws, r.RooAddPdf(name+'_model','model ({})'.format(name),sig_pdf,bkg_pdf,fsig))
        return None # just in case


    def DmModelBinFlip(self, ws, name, obsname, nevs, xth=None, mtype=0, ratios=True):
        """Define a fit model with different layers of complexity
         mtype== 0 : base line, JSU + G1 + G2
                 1 : simpler, JSU + G1
                 2 : simplest, JSU
                 3 : complex, JSU + G1 + G2 + G3
                 4 : classic, G1 + G2
                 5 : classic complex, G1 + G2 + G3
                 6 : Johnson + 1 Gaussian low correlations
          mtype+ 0 : RooThresholdDAcp
          mtype+10 : RooThreshold
          mtype+20 : RooDstD0BG

        Args:
            ws (RooWorkspace): the workspace
            name (str): the name of the signal pdf
            obsname (str): the observable name
            nevs (int): number of events of the extended model.
            xth (float, optional): the threshold value. Defaults to None.
            mtype (int, optional): the model choice. Defaults to 0.
            ratios (bool, optional): whether the model is used to calculate bin-flip ratios. Defaults to True.

        Returns:
            RooSimultaneousPdf: the signal+background model
        """
        x = self.GetObservable(ws,obsname)
        if xth is None: xth = x.getMin()

        sig_type = mtype%10
        sig_pdf = self.DmSignal(ws, name, obsname, sig_type)

        bkg_type = int(mtype/10)
        bkg_pdf = self.DmBackground(ws, name, obsname, xth, bkg_type)

        # define ratios for bin-flip
        Rb_sig, ns, ns_minus_b, ns_plus_b, nb_minus_b, nb_plus_b = [], [], [], [], [], []
        model_minus_b, model_plus_b = [], []
        for i in range(1, 9):
            if ratios:
                # signal ratios
                Rb_sig.append(WS(ws, r.RooRealVar(name+f'_R{i}_sig','R_{{{}}} (sig) ({})'.format(i, name),0.5,0.0,1.0)))
                # signal yields
                ns.append(WS(ws, r.RooRealVar(name+f'_nsig_{i}','nsig_{{{}}} ({})'.format(i, name),0.5*nevs,0,nevs)))
                ns[-1].setError(0.05*nevs)
                ns_minus_b.append(r.RooFormulaVar(name+f'_nsig_minus_b_{i}','@0*@1/(1+@1)',r.RooArgList(ns[-1],Rb_sig[-1])))
                ns_plus_b.append(r.RooFormulaVar(name+f'_nsig_plus_b_{i}','@0/(1+@1)',r.RooArgList(ns[-1],Rb_sig[-1])))
            else:
                # for sweights keep yields the same
                ns_minus_b.append(WS(ws, r.RooRealVar(name+f'_nsig_minus_b_{i}','nsig (-{}) ({})'.format(i, name),0.5*nevs,0,nevs)))
                ns_minus_b[-1].setError(0.05*nevs)
                ns_plus_b.append(WS(ws, r.RooRealVar(name+f'_nsig_plus_b_{i}','nsig (+{}) ({})'.format(i, name),0.5*nevs,0,nevs)))
                ns_plus_b[-1].setError(0.05*nevs)
            # background yields
            nb_minus_b.append(WS(ws, r.RooRealVar(name+f'_nbkg_minus_b_{i}','nbkg (-{}) ({})'.format(i, name),0.5*nevs,0,nevs)))
            nb_minus_b[-1].setError(0.05*nevs)
            nb_plus_b.append(WS(ws, r.RooRealVar(name+f'_nbkg_plus_b_{i}','nbkg (+{}) ({})'.format(i, name),0.5*nevs,0,nevs)))
            nb_plus_b[-1].setError(0.05*nevs)
            # models for bin-flip
            model_minus_b.append(WS(ws, r.RooAddPdf(name+f'_model_minus_b_{i}','model (-{}) ({})'.format(i, name),
                                r.RooArgList(sig_pdf,bkg_pdf),r.RooArgList(ns_minus_b[-1],nb_minus_b[-1]))))
            model_plus_b.append(WS(ws, r.RooAddPdf(name+f'_model_plus_b_{i}','model (+{}) ({})'.format(i, name),
                                r.RooArgList(sig_pdf,bkg_pdf),r.RooArgList(ns_plus_b[-1],nb_plus_b[-1]))))
        # create a simultaneous pdf
        category = WS(ws, r.RooCategory(name+'_bin_cat','category ({})'.format(name)))
        for i in range(1, 9):
            category.defineType('minus_{}'.format(i))
            category.defineType('plus_{}'.format(i))
        simpdf = WS(ws, r.RooSimultaneous(name+'_model','simpdf ({})'.format(name),category))
        for i in range(1, 9):
            simpdf.addPdf(model_minus_b[i-1],'minus_{}'.format(i))
            simpdf.addPdf(model_plus_b[i-1],'plus_{}'.format(i))
        return simpdf

    # Non-breaking snake_case aliases for public API.
    simple_workspace = SimpleWorkspace
    get_observable = GetObservable
    gaussian = Gaussian
    two_gaussians = TwoGaussians
    three_gaussians = ThreeGaussians
    johnson = Johnson
    johnson_plus_gaussian = JohnsonPlusGaussian
    dm_signal = DmSignal
    dm_background = DmBackground
    dm_model = DmModel
    dm_model_bin_flip = DmModelBinFlip
