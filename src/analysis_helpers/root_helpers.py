import os
import re
from ._root_import import import_root_with_proxy as _import_root_with_proxy, is_root_available as _is_root_available, require_root as _require_root

r, _HAS_ROOT = _import_root_with_proxy()
from array import array
import pandas as pd
import numpy as np
import uproot

def import_root_with_proxy():
    """Import ROOT with a proxy to avoid issues with ROOT's global state."""
    return _import_root_with_proxy()


def is_root_available():
    """Return whether PyROOT can be imported."""
    return _is_root_available(_HAS_ROOT)


def require_root():
    """Raise a clear exception if PyROOT is not available."""
    _require_root(
        _HAS_ROOT,
        "PyROOT is not available. Install and configure ROOT to use this function.",
    )

##########
# Load libraries
##
ROOTLibraries = ['Core','RIO','Hist','Graf','Graf3d','Postscript','Gpad',
                 'RooFit','RooFitCore','Tree','MathCore','Foam','Physics']

ROOT2ArrayTypes = {
    'C': 'c', # a character string terminated by the 0 character
    'B': 'b', # an 8 bit signed integer (Char_t)
    'b': 'B', # an 8 bit unsigned integer (UChar_t)
    'S': 'h', # a 16 bit signed integer (Short_t)
    's': 'H', # a 16 bit unsigned integer (UShort_t)
    'I': 'i', # a 32 bit signed integer (Int_t)
    'i': 'I', # a 32 bit unsigned integer (UInt_t)
    'F': 'f', # a 32 bit floating point (Float_t)
    'D': 'd', # a 64 bit floating point (Double_t)
    'L': 'l', # a 64 bit signed integer (Long64_t)
    'l': 'L', # a 64 bit unsigned integer (ULong64_t)
    'O': 'i'  # a boolean (Bool_t)
    }

ROOT2ArrayTypes_Long = {
    'C'        : 'c', # a character string terminated by the 0 character
    'Char_t'   : 'b', # an 8 bit signed integer (B)
    'UChar_t'  : 'B', # an 8 bit unsigned integer (b)
    'Short_t'  : 'h', # a 16 bit signed integer (S)
    'UShort_t' : 'H', # a 16 bit unsigned integer (s)
    'Int_t'    : 'i', # a 32 bit signed integer (I)
    'UInt_t'   : 'I', # a 32 bit unsigned integer (i)
    'Float_t'  : 'f', # a 32 bit floating point (F)
    'Double_t' : 'd', # a 64 bit floating point (D)
    'Long64_t' : 'l', # a 64 bit signed integer (L)
    'ULong64_t': 'L', # a 64 bit unsigned integer (l)
    'Bool_t'   : 'i'  # a boolean (O)
    }

Array2ROOTTypes = {
    'c': 'C', # a character string terminated by the 0 character
    'b': 'B', # an 8 bit signed integer (Char_t)
    'B': 'b', # an 8 bit unsigned integer (UChar_t)
    'h': 'S', # a 16 bit signed integer (Short_t)
    'H': 's', # a 16 bit unsigned integer (UShort_t)
    'i': 'I', # a 32 bit signed integer (Int_t)
    'I': 'i', # a 32 bit unsigned integer (UInt_t)
    'f': 'F', # a 32 bit floating point (Float_t)
    'd': 'D', # a 64 bit floating point (Double_t)
    'l': 'L', # a 64 bit signed integer (Long64_t)
    'L': 'l', # a 64 bit unsigned integer (ULong64_t)
    }

Python2ROOTTypes = {
    'character': 'C',
    'int'      : 'I',
    'long'     : 'L',
    'float'    : 'F',
    }


def LoadCompiledLibraries(libraries=None):
    """Load C++ Compiled libraries

    Args:
        libraries (list, optional): A list of C++ compiled library paths. Defaults to None.
    """
    if libraries is None: 
        return
    require_root()
    for lib in libraries:
        # gSystem.Load returns 0 (loaded), 1 (already loaded) or a negative error code
        if r.gSystem.Load(lib) < 0:
            raise OSError(f"Could not load the compiled library {lib}")
    return


def DefineTree(variables, name='tree', title= 'a tree for my variable'):
    """Given a set of variables in the format of a dictionary, a ROOT TTree object is created. 
    The `variables` dictionary should have the form
    ```
    variables = { <str>vname: <str>vtype }
    ```
    where 
    * `vname`: the name of the variable,
    * `vtype`: the type of the variable, one of the `ROOT2ArrayTypes.keys()`

    Args:
        variables (dict): a dictionary with variable names and their respective type.
        name (str, optional): the name of the ROOT TTree object. Defaults to 'tree'.
        title (str, optional): the title of the ROOT TTree objects. Defaults to 'a tree for my variable'.

    Returns:
        dict: ``{'tree': ROOT.TTree, 'vars': {name: array.array}}``. The arrays in
        ``vars`` are the memory buffers the branches point to: keep the returned
        dictionary (or at least ``vars``) alive for as long as the tree is filled,
        and set values through them (``vars['x'][0] = ...``).
    """    
    require_root()
    t = r.TTree(name,title)
    t.SetDirectory(0)
    Vars = {}
    leaflist = {}
    for vname, vtype in variables.items():
        if vtype == 'C':
            # a character string: a 'c' typecode does not exist in Python 3
            Vars.update( { vname : array('b', [0] * 256) } )
        else:
            Vars.update( { vname : array( ROOT2ArrayTypes[vtype],[0]) } )
        leaflist[vname] = vtype
    for var,args in Vars.items():
        print(var,args,args[0],type(args[0]).__name__,args.typecode)
        # use the requested ROOT type code: 'O' (Bool_t) and 'I' share the array
        # typecode 'i', so it cannot be recovered from the array
        t.Branch(var, args, '%s/%s' % (var, leaflist[var]) )
#        Vars.update( { vname : array('i' if vtype == 'I' else 'f',[0]) })
#    for var,args in Vars.items(): t.Branch(var, args, '%s/%s' % (var, 'I' if type(args[0]) == type(0) else 'F'))
    t.Print()
    return dict(tree=t, vars=Vars)

def GetTreeVariables(t):
    """Returns the dictionary of variables and types from TTree branches

    Args:
        t (ROOT.TTree): The ROOT TTree object
    """
    require_root()
    tvars = {}
    for l in t.GetListOfLeaves():
        tvars.update( {l.GetName(): Array2ROOTTypes[ROOT2ArrayTypes_Long[l.GetTypeName()]] } )
    return tvars
    

def SaveTree(t, fname):
    """Save a TTree into a file

    Args:
        t (ROOT.TTree): A ROOT TTree object
        fname (str): The file name
    """    
    require_root()
    # Save a tree
    f = r.TFile(fname, 'recreate')
    f.cd()
    t.Write()
    t.SetDirectory(0)
    f.Close()
    print('tree '+t.GetName()+' is saved to file '+fname)
    return

def SaveTrees(trees, fname):
    """Save many TTrees into a file

    Args:
        trees (list): a list of TTree objects
        fname (str): the file name
    """    
    require_root()
    # Save trees
    f = r.TFile(fname, 'recreate')
    f.cd()
    for t in trees:
        t.Write()
        t.SetDirectory(0)
        print('tree '+t.GetName()+' is saved to file '+fname)
    f.Close()
    return

def ReduceTree(t, fname, nentries=None, cut='', firstentry=0, options=''):
    """Reduce a TTree to a new one and save it to a file

    Args:
        t (ROOT.TTree): A ROOT TTree object
        fname (str): The file name
        nentries (int, optional): The number of entries to copy. Defaults to r.kMaxEntries.
        cut (str, optional): A selection to be made on the ROOT TTree branches. Defaults to ''.
        firstentry (int, optional): The first entry to copy. Defaults to 0.
        options (str, optional): Options to run the `ROOT.TTree.CopyTree()` function. Defaults to ''.
    """     
    require_root()
    if nentries is None:
        nentries = r.TTree.kMaxEntries

    # Create a new tree
    f = r.TFile(fname,'recreate')
    t_new = t.CopyTree(cut,options,nentries,firstentry)
    t_new.Write()
    t_new.SetDirectory(0)
    f.Close()
    print('tree '+t.GetName()+' is reduced to file '+fname)
    return
    
def ConvertTChain2DataFrame(ch,columns=None):
    """Convert a TChain to pandas.DataFrame

    Args:
        ch (r.TChain): a ROOT TChain object
        columns (list, optional): list of variables to save in the data frame. Defaults to None.

    Returns:
        pandas.DataFrame: the output data frame
    """    
    require_root()
    if columns is None: columns = [i.GetName() for i in ch.GetListOfLeaves()]
    rdf = r.RDataFrame(ch)
    df  = pd.DataFrame(rdf.AsNumpy(columns=columns))
    return df

def Canvas(name='c1', width=600, height=600, title=''):
    """A dictionary with a ROOT TCanvas and extra objects

    Args:
        name (str, optional): the name of the TCanvas. Defaults to 'c1'.
        width (int, optional): the width of the TCanvas. Defaults to 600.
        height (int, optional): the height of the TCanvas. Defaults to 600.
        title (str, optional): the title of the TCanvas. Defaults to ''.

    Returns:
        dict: {'canvas': ROOT.TCanvas, 'extra': <list>}
    """
    require_root()
    if title=='':title=name
    canvas = r.TCanvas(name, title, width, height)
    # Avoid crashes at Python shutdown due to TCanvas double deletion via CPyCppyy.
    r.SetOwnership(canvas, False)
    return {'canvas': canvas, 'extra':[]}

def SaveCansAsPdf(pdfName, cans):
    """Save a list of TCanvas objects into a single PDF file.

    Args:
        pdfName (str): the output file name, with or without the ``.pdf`` suffix.
        cans (list): the ``ROOT.TCanvas`` objects to save, one per page.
    """
    require_root()
    # formerly known as SavePdf
    print('Saving',[can.GetName() for can in cans])
    if len(cans) == 0:
        return
    # accept both "name" and "name.pdf"
    path = pdfName if str(pdfName).endswith('.pdf') else str(pdfName)+'.pdf'
    if len(cans) == 1:
        # "(" opens a multi-page file and only ")" closes it: a single canvas is a plain print
        cans[0].Print(path)
        return
    idxmax = len(cans)-1
    for idx, can in enumerate(cans):
        if idx==0: can.Print(path+"(")
        elif idx==idxmax: can.Print(path+")")
        else: can.Print(path)
    return


def TTree2Array(tree, leaves=None):
    """Transform a ROOT TTree into a numpy array.

    ROOT's ``RDataFrame(tree).AsNumpy(...)`` does not support in-memory TTrees that
    are not linked to a file. In that case, fall back to reading the entries one by one.

    Args:
        tree (TTree): the ROOT TTree object
        leaves (list, optional): the list of leaves to be transformed. Defaults to all leaves.

    Returns:
        array: The numpy array
    """
    require_root()
    if leaves is None:
        leaves = [l.GetName() for l in tree.GetListOfLeaves()]
    if not leaves:
        return np.empty((0, 0), dtype=float)

    available = {l.GetName() for l in tree.GetListOfLeaves()}
    unknown = [leaf for leaf in leaves if leaf not in available]
    if unknown:
        raise ValueError(f"Leaves {unknown} not found in tree {tree.GetName()}")

    # implicit multi-threading is process-global: restore the previous state
    imt_was_enabled = None
    try:
        imt_was_enabled = r.IsImplicitMTEnabled()
        r.EnableImplicitMT()
        rdf = r.RDataFrame(tree)
        d = rdf.AsNumpy(columns=leaves)
        return np.column_stack([d[leaf] for leaf in leaves])
    except Exception:
        rows = []
        for entry in range(tree.GetEntries()):
            tree.GetEntry(entry)
            row = []
            for leaf in leaves:
                val = getattr(tree, leaf)
                if hasattr(val, 'value'):
                    val = val.value
                row.append(float(val))
            rows.append(row)
        if not rows:
            return np.empty((0, len(leaves)), dtype=float)
        return np.asarray(rows)
    finally:
        if imt_was_enabled is False:
            r.DisableImplicitMT()


def ROOT2MPLLineStyle(lineStyle):
    """A function to convert ROOT line styles to Matplotlib line styles

    Args:
        lineStyle (int): ROOT line style index

    Returns:
        str: matplotlib line style
    """
    if lineStyle not in [1,2,3,4,5,6,7,8,9,10]:
        return 'solid'
    mpl_line_styles = {
        1: 'solid',
        2: 'dashed',
        3: 'dotted',
        4: 'densely dashdotted',
        5: 'dashdotted',
        6: 'densely dashdotdotted',
        7: 'densely dashed',
        8: 'dashdotdotted',
        9: 'long dash with offset',
        10: 'dashdot'
    }
    return mpl_line_styles[lineStyle]


def ROOT2MPLColor(color):
    """A function to convert ROOT colors to Matplotlib colors

    Args:
        color (TColor): ROOT TColor object

    Returns:
        str: matplotlib color name
    """    
    require_root()
    name = color.GetName().lower()
    # ROOT constants are named kBlue, kRed, ...
    if name.startswith('k'):
        name = name[1:]
    if name in ['blue','orange','green','red','purple','brown','pink','gray','olive','cyan']:
        return 'tab:{}'.format(name)
    # any other colour: use its actual RGB value instead of silently returning blue
    return '#{:02x}{:02x}{:02x}'.format(*(int(round(255*c)) for c in (color.GetRed(), color.GetGreen(), color.GetBlue())))


# ROOT TLatex commands that have a matplotlib mathtext equivalent (``#name`` -> ``\name``)
_MPL_MATH_COMMANDS = frozenset("""
    alpha beta gamma delta epsilon varepsilon zeta eta theta iota kappa lambda mu nu xi pi rho
    sigma tau upsilon phi varphi chi psi omega
    Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
    pm mp times cdot circ bullet ell hbar infty partial nabla perp parallel
    rightarrow leftarrow leftrightarrow Rightarrow Leftarrow approx neq leq geq
    sum int prod sqrt frac hat tilde vec dot ddot
""".split())
# ROOT text-style commands with a different mathtext name
_ROOT_TO_MPL_STYLE = {'it': 'mathit', 'bf': 'mathbf', 'rm': 'mathrm', 'bar': 'overline'}
_ROOT_COMMAND = re.compile(r'#([A-Za-z]+)(\[[^\]]*\])?')
# a plain word (optionally in brackets/with punctuation) is kept outside math mode
_PLAIN_WORD = re.compile(r'[\[(]*[A-Za-z]{2,}[\])]*[.,;:!?]*')
# an identifier with bare underscores (``my_var``): not a subscript, keep as plain text
_IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)+[.,;:!?]*')


def _root_command_to_mpl(match):
    name = match.group(1)
    if name in _ROOT_TO_MPL_STYLE:
        return '\\' + _ROOT_TO_MPL_STYLE[name]
    if name in _MPL_MATH_COMMANDS:
        return '\\' + name
    return ''  # no mathtext equivalent (#splitline, #font, #color, ...): drop the command


def _is_root_math_token(token):
    """Whether a whitespace-free token contains TLatex/math markup or is formula-like."""
    if '#' in token or '^' in token or '_{' in token:
        return True
    return _PLAIN_WORD.fullmatch(token) is None and _IDENTIFIER.fullmatch(token) is None


def ROOT2MPLText(text):
    """A function to convert ROOT text to Matplotlib text

    Only the parts of the text that need it are put in math mode: a string that
    is a formula (``"#Delta m = m(D^{*+}) - m(D^{0})"``) becomes one ``$...$``
    block, while plain words around it stay outside (``"B^{0} signal"`` becomes
    ``"$B^{0}$ signal"``, so the space and the upright font are kept). A bare
    underscore (``my_var``) is not a subscript; use ``_{...}``.

    Supported TLatex: Greek letters and common symbols (``#Delta``, ``#pm``,
    ``#rightarrow``, ...), ``^{}``, ``_{}``, ``#it{}``, ``#bf{}``, ``#rm{}``,
    ``#bar{}``, ``#hat{}``, ``#vec{}``, ``#sqrt{}``, ``#frac{}{}``. Commands
    without a mathtext equivalent (``#splitline``, ``#font``, ``#color``, ...) are
    removed and their arguments kept, instead of failing when matplotlib draws.

    Args:
        text (str): the text to convert

    Returns:
        str: matplotlib text
    """
    mpl_text = str(text)
    if '#' not in mpl_text and '^' not in mpl_text and '_{' not in mpl_text:
        return mpl_text

    out, run, pending_space = [], [], ''
    for chunk in re.split(r'(\s+)', mpl_text):
        if chunk == '' :
            continue
        if chunk.isspace():
            pending_space += chunk
            continue
        if _is_root_math_token(chunk):
            # extend the current math run (the whitespace between its tokens stays inside)
            if run:
                run.append(pending_space)
            elif pending_space:
                out.append(pending_space)
            run.append(chunk)
        else:
            if run:
                out.append('$' + ''.join(run) + '$')
                run = []
            out.append(pending_space + chunk)
        pending_space = ''
    if run:
        out.append('$' + ''.join(run) + '$')
    if pending_space:
        out.append(pending_space)

    def convert_math(m):
        body = _ROOT_COMMAND.sub(_root_command_to_mpl, m.group(1))
        return '$' + body.replace('%', r'\%') + '$'

    return re.sub(r'\$(.*?)\$', convert_math, ''.join(out), flags=re.S)


# Create and save histograms using uproot
def save_np_histograms_uproot(histograms_dict, filename):
    """Save multiple numpy histograms to a ROOT file with uproot

    Args:
        histograms_dict (dict): A dictionary of histograms to save.
        filename (str): The name of the output ROOT file.
    """
    with uproot.recreate(filename) as f:
        for name, (hist_values, bin_edges) in histograms_dict.items():
            # Convert numpy histogram to ROOT-compatible format
            f[name] = (hist_values, bin_edges)
    return


def load_np_histograms_uproot(filename):
    """Load numpy histograms from a ROOT file with uproot

    Args:
        filename (str): The name of the input ROOT file.

    Returns:
        dict: A dictionary of histograms.
    """
    # only uproot is needed: no ROOT required
    histograms = {}
    with uproot.open(filename) as f:
        for key in f.keys(cycle=None):
            # skip trees, strings, ... that have no numpy representation
            if not f.classname_of(key).startswith(('TH1', 'TH2', 'TH3', 'TProfile')):
                continue
            histograms[key] = f[key].to_numpy()  # Returns (values, edges)
    return histograms