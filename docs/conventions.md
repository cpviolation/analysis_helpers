# Conventions

These rules hold across the package. Knowing them saves a trip to the API
reference.

## Inputs

**Arrays can be NumPy, awkward, or lists.** Functions that take event data
convert awkward arrays and lists to NumPy internally (through
[`utils.to_numpy`][analysis_helpers.utils.to_numpy]). pandas Series work
wherever a NumPy array does.

**Functions are vectorised.** The kinematics, Dalitz and statistics helpers
accept scalars or arrays and broadcast like NumPy ufuncs, so the same call
works on one candidate or on a whole column.

**Multi-dimensional samples are `(N, d)` arrays.** A 2D binning takes an
`(N, 2)` array, a Dalitz-plot sample is `(N, 2)` with columns
`(m2ab, m2bc)`, and so on. Build one from separate columns with
`np.column_stack([x, y])`.

**Randomness is reproducible on request.** Every sampler takes an optional
`rng` argument (a `numpy.random.Generator`). Without it, the global
`np.random` state is used.

## Outputs

**Values come with their uncertainties.** Functions that estimate something
return the value and its error together, usually as a tuple:

```python
asym, asym_err = get_asymmetry_array(n1, n2)
eff, (low, high) = get_efficiency(passed, total, edges)
sig, sig_err = significance(Nsb, Nb)
```

**Undefined values are NaN, not exceptions.** An empty bin gives a NaN
efficiency or asymmetry, and a ratio with a zero denominator gives NaN or
`inf`, without a NumPy warning. Use `np.isnan` to mask them before you plot or
fit.

**Plot functions return `(fig, ax)`.** This holds whether or not you pass an
`ax`. When you pass one, `fig` is the figure it belongs to. Functions that
draw several panels return the axes they drew on; see each docstring.

**Out-of-range events get bin ID `-1`.** The `get_bin_id*` functions never
raise on events outside the binning. Filter them with `ids >= 0`.

## Problems are warnings, not silence

Readers and fitters emit a `RuntimeWarning` when something is likely wrong
but recoverable: an unreadable file, an unknown branch, a missing tree, or a
weighted dataset fitted without a weight-aware error treatment. Turn them into
errors while developing:

```python
import warnings
warnings.simplefilter("error", RuntimeWarning)
```

## Naming

Most of the package uses `snake_case`. The ROOT-facing classes (`FitUtils`,
`FitModels`, `DalitzKinematics`) keep their original `CamelCase` method names
for backward compatibility. Where `snake_case` aliases exist, both names
work. For example, `DalitzKinematics.m_sq_min` and `DalitzKinematics.mSqMin`
are the same method, and `fit.add_to_workspace` is the same as `fit.WS`.
