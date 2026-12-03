"""Analysis of collections of fit-result files (``FitAnalyser``).

Re-exported from :mod:`analysis_helpers.fit` for backward compatibility.
"""
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .plotting import configure_plot_layout


class FitAnalyser:
    """Analyse a collection of fit-result files.

    Args:
        fit_results_files (list, optional): paths of the fit-result files. Defaults to an empty list.
        fit_utils (FitUtils, optional): the helper used to parse the files. Defaults to a new ``FitUtils``.
    """
    def __init__(self, fit_results_files=None, fit_utils=None):
        self.results = [] if fit_results_files is None else fit_results_files
        if fit_utils is None:
            from .fit import FitUtils  # deferred: fit re-exports this module
            fit_utils = FitUtils()
        self.fu = fit_utils
        self.df = self.fit_results_to_dataframe()
        return
    
    def fit_results_to_dataframe(self, fit_results_files=None):
        """Convert fit results to a pandas dataframe

        Args:
            fit_results_files (list, optional): list of fit results files. Defaults to [].

        Returns:
            (pandas.DataFrame): a dataframe with the fit results
        """
        if fit_results_files is None or len(fit_results_files)==0:
            fit_results_files = self.results
        records = []
        for file_path in fit_results_files:
            res_dict = self.fu.resultsToDictionary(file_path)
            row = {'file_path': file_path}
            for name in res_dict['variables']:
                    row[name] = res_dict['variables'][name]['val']
                    row[name+'_err'] = res_dict['variables'][name]['err']
            records.append(row)
        df = pd.DataFrame(records)
        return df
    
    def _value_columns(self):
        """Columns holding fitted values: neither the file path nor the ``<name>_err`` columns."""
        cols = set(self.df.columns)
        return [c for c in self.df.columns
                if c != 'file_path' and not (c.endswith('_err') and c[:-4] in cols)]

    def identify_outliers(self, variable, threshold=5):
        """Identify outliers in a given variable based on a threshold.

        Args:
            variable (str): The variable to check for outliers.
            threshold (float): The z-score threshold to identify outliers.

        Returns:
            pd.DataFrame: DataFrame containing the outlier rows.
        """
        if variable not in self.df.columns:
            raise ValueError(f'Variable {variable} not found in DataFrame columns')
        mean = self.df[variable].mean()
        std = self.df[variable].std()
        n = self.df[variable].count()
        # with the sample standard deviation |z| <= (n-1)/sqrt(n)
        if n > 1 and (n - 1) / np.sqrt(n) <= threshold:
            warnings.warn(
                f'With {n} fits no point can exceed a z-score of {threshold}; '
                'no outlier can be identified', RuntimeWarning)
        z_scores = (self.df[variable] - mean) / std
        outliers = self.df[abs(z_scores) > threshold]
        return outliers

    def print_file_with_outliers(self):
        """Print file paths of fits that contain outliers.
        """
        outlier_files = {}
        for column in self._value_columns():
            outliers = self.identify_outliers(column)
            for _, row in outliers.iterrows():
                if row['file_path'] not in outlier_files:
                    outlier_files[row['file_path']] = {}
                outlier_files[row['file_path']][column] = row[column]
        print("Files with outliers:")
        for file_path, value in outlier_files.items():
            print(f"{file_path}: {value}")
        return
    
    def print_bad_fits(self):
        """Print file paths of fits that are not good.
        """
        bad_fits = []
        for index, row in self.df.iterrows():
            fr = row['file_path']
            if not self.fu.IsGoodFit(fr):
                bad_fits += [fr]
        print("Bad fits:")
        for bf in bad_fits:
            print(bf)
        return

    def search_variables_close_to_boundaries(self, z=2., level=1):
        """Search for variables that are close to their boundaries in the fit results.

        Args:
            z (float, optional): Multiplier for the error to define closeness. Defaults to 2..

        Returns:
            dict: A dictionary with file paths as keys and lists of problematic variables as values.
        """
        problematic_fits = {}
        for index, row in self.df.iterrows():
            fr = row['file_path']
            res_dict = self.fu.resultsToDictionary(fr)
            problematic_vars = []
            for var in res_dict['variables'].keys():
                vinfo = res_dict['variables'][var]
                code = self.fu.check_variable(vinfo, z=z)
                if code > level:
                    problematic_vars.append((vinfo['name'], code))
            if len(problematic_vars) > 0:
                problematic_fits[fr] = problematic_vars
        return problematic_fits
    
    def plot_variable_distributions(self, selected_vars=None, pull=False, prevent_overlap=True):
        """Plot distributions of fit variables with optimal square grid layout.

        Args:
            selected_vars (list, optional): List of variables to plot. If None, plots all non-error variables.
            pull (bool): Whether to plot pulls instead of raw values.
            prevent_overlap (bool): Whether to apply text overlap prevention techniques.

        Returns:
            tuple: (fig, axes) matplotlib figure and axes objects.
        """
        
        variables_to_plot = self._value_columns()
        if selected_vars is not None:
            variables_to_plot = [var for var in selected_vars if var in variables_to_plot]
        
        n_plots = len(variables_to_plot)
        if n_plots == 0:
            return None, None
        
        # Calculate optimal grid dimensions (as square as possible)
        n_cols = int(math.ceil(math.sqrt(n_plots)))
        n_rows = int(math.ceil(n_plots / n_cols))
        
        # Create subplots with optimal layout and padding
        fig = plt.figure(figsize=(4*n_cols, 3*n_rows))  # Smaller individual plot size
        
        # Plot each variable
        axs = []
        for i, column in enumerate(variables_to_plot):
            ax = fig.add_subplot(n_rows, n_cols, i + 1)
            if pull:
                mean = self.df[column].mean()
                std = self.df[column].std()
                pulls = (self.df[column] - mean) / std
                mplhep.histplot(np.histogram(pulls.dropna(), 30), histtype='fill', alpha=0.6, ax=ax)
                #ax.hist(pulls.dropna(), bins=30, alpha=0.7)
                ax.set_xlabel(f'Pulls of {column}', fontsize=9)
            else:
                mplhep.histplot(np.histogram(self.df[column].dropna(), 30), histtype='fill', alpha=0.6, ax=ax)
                ax.set_xlabel(column, fontsize=9)

            # Set title with wrapping for long variable names
            title = column
            if len(title) > 20:  # Wrap long titles
                words = title.split('_')
                if len(words) > 1:
                    mid = len(words) // 2
                    title = '_'.join(words[:mid]) + '\n' + '_'.join(words[mid:])
            ax.set_title(title, fontsize=10, pad=8)
            
            # Set labels with appropriate font size
            ax.set_ylabel('Frequency', fontsize=9)
            
            # Rotate x-axis labels if needed to prevent overlap
            ax.tick_params(axis='x', labelsize=8, rotation=45)
            ax.tick_params(axis='y', labelsize=8)
            
            ax.grid(True, alpha=0.3)
            axs.append(ax)
        
        # Configure layout to prevent overlapping
        if prevent_overlap:
            configure_plot_layout(fig, method='tight_layout')
        
        return fig, axs
