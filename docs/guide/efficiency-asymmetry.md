# Efficiencies, asymmetries and ratios

## Efficiency in bins

[`get_efficiency`][analysis_helpers.efficiency.get_efficiency] histograms the
`passed` and `total` samples with the same edges and returns the efficiency in
each bin, with a lower and an upper bound:

```python
import numpy as np
from analysis_helpers.efficiency import get_efficiency

rng = np.random.default_rng(42)
total = rng.exponential(2.0, 100_000)
passed = total[rng.uniform(size=total.size) < 0.3 + 0.1 * np.tanh(total - 2)]

edges = np.linspace(0, 10, 21)
eff, (low, high) = get_efficiency(passed, total, edges)
```

`passed` must be a **subset** of `total` (the same candidates, after a
selection), not an independent sample.

The interval depends on whether the sample is weighted:

| Inputs | Interval | Notes |
|---|---|---|
| unweighted | binomial: $\varepsilon \pm \sqrt{\varepsilon(1-\varepsilon)/N}$ | Symmetric. It collapses to zero width at $\varepsilon = 0$ or $1$. |
| `weights_total` given | Wilson score interval, using the effective number of events $N_\text{eff} = (\sum w)^2 / \sum w^2$ | Stays inside $[0, 1]$ and is sensible near the boundaries. |

```python
w = rng.normal(1.0, 0.2, total.size)          # e.g. sWeights or correction weights
eff_w, (low_w, high_w) = get_efficiency(
    passed, total, edges,
    weights_passed=w[:passed.size],           # weights of the passing candidates
    weights_total=w,
)
```

Efficiencies are clipped to $[0, 1]$. With negative weights (sWeights),
removing mostly-negative candidates can push the raw ratio above 1. Bins with
no events give NaN.

If you already have the counts per bin, use
[`get_efficiency_array(passed_counts, total_counts, sumw2_total=None)`][analysis_helpers.efficiency.get_efficiency_array]
directly. [`get_sumw2`][analysis_helpers.efficiency.get_sumw2] computes the
per-bin $\sum w^2$ for it.

The module also exposes the building blocks:
[`wilson_interval`][analysis_helpers.efficiency.wilson_interval],
[`binomial_error`][analysis_helpers.efficiency.binomial_error],
[`weighted_quantile`][analysis_helpers.efficiency.weighted_quantile] and
[`weighted_std`][analysis_helpers.efficiency.weighted_std].

## Asymmetries

For two yields $n_1$ and $n_2$ (for example $D^0$ and $\bar D^0$ counts per
bin), [`get_asymmetry_array`][analysis_helpers.asymmetry.get_asymmetry_array]
returns

$$
A = \frac{n_1 - n_2}{n_1 + n_2}, \qquad
\sigma_A^2 = 4\,\frac{n_2^2\sigma_1^2 + n_1^2\sigma_2^2 - 2\rho\, n_1 n_2 \sigma_1\sigma_2}{(n_1+n_2)^4}
$$

```python
from analysis_helpers.asymmetry import get_asymmetry_array

bins = np.linspace(-5, 5, 21)
n_plus, _ = np.histogram(rng.normal(+0.02, 1, 50_000), bins=bins)
n_minus, _ = np.histogram(rng.normal(-0.02, 1, 50_000), bins=bins)

A, A_err = get_asymmetry_array(n_plus, n_minus)
```

- By default $\sigma_i = \sqrt{n_i}$ (Poisson). For weighted yields, pass the
  per-bin $\sum w^2$ as `sumw2_arr1` and `sumw2_arr2`.
- `correlation=ρ` accounts for correlated yields, for example two yields from
  the same simultaneous fit.
- Bins with $n_1 + n_2 = 0$ give NaN for both $A$ and $\sigma_A$.

## Ratios and covariances

```python
from analysis_helpers.statistics import unc_ratio, covariance_from_correlation

unc_ratio(100, 400)                    # 0.0280: uncertainty on 100/400, Poisson errors
unc_ratio(100, 400, s1=12.0, s2=25.0)  # with explicit uncertainties

covariance_from_correlation(50, [1.0, 2.0])
# [[0.5, 1.0],
#  [1.0, 2.0]]
```

[`unc_ratio`][analysis_helpers.statistics.unc_ratio] assumes the two
measurements are **independent**. For a ratio where the numerator is a
subset of the denominator, use an efficiency instead.

!!! warning "`covariance_from_correlation` scales the diagonal too"
    It returns $\rho\,\sigma_i\sigma_j$ for **every** element, including
    $i = j$. Its output is the correlated part of a covariance matrix. To
    build a full covariance with variances on the diagonal, set the diagonal
    yourself:
    ```python
    cov = covariance_from_correlation(50, sigma)
    np.fill_diagonal(cov, np.square(sigma))
    ```

## Plotting

[`plot_efficiency`][analysis_helpers.plotting_hep.plot_efficiency],
[`plot_efficiency2d`][analysis_helpers.plotting_hep.plot_efficiency2d],
[`plot_efficiency_with_distribution`][analysis_helpers.plotting_hep.plot_efficiency_with_distribution]
and [`plot_asymmetry2d`][analysis_helpers.plotting_hep.plot_asymmetry2d] call
the functions above and draw the result. See [Plotting](plotting.md#efficiencies-and-asymmetries).
