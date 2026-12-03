# Dalitz plots and phase space

A three-body decay $D \to ABC$ is fully described by two squared invariant
masses, conventionally $m^2_{AB}$ and $m^2_{BC}$ (the third follows from
$m^2_{AB} + m^2_{BC} + m^2_{AC} = m_D^2 + m_A^2 + m_B^2 + m_C^2$). Two modules
cover this:

- `analysis_helpers.phasespace`: phase-space **objects** that know their
  boundary, generate uniform samples, and convert between variables. Use them
  for toys, normalisation integrals and efficiency maps.
- `analysis_helpers.dalitz`: standalone **functions** (two-body momentum,
  helicity angle) and the `DalitzKinematics` class for kinematic limits and the
  boundary contour.

## Defining a phase space

```python
import numpy as np
from analysis_helpers.phasespace import DalitzPhaseSpace

mK, mpi, mD = 0.493677, 0.13957, 1.86484           # GeV
phsp = DalitzPhaseSpace(ma=mK, mb=mpi, mc=mpi, md=mD)  # D0 -> K- pi+ pi0, say
```

Points are arrays whose last axis is `(m2ab, m2bc)`. Optional arguments
restrict the region:

- `mabrange`, `mbcrange`, `macrange`: `(min, max)` ranges of the
  **unsquared** masses.
- `symmetric=True`: keep only $m^2_{BC} > m^2_{AB}$, for decays with two
  identical particles.

## Sampling

```python
rng = np.random.default_rng(7)
pts = phsp.uniform_sample(100_000, rng=rng)   # (N_kept, 2), all inside
phsp.inside(pts).all()                         # True
```

`uniform_sample(size)` generates `size` points in the bounding box and keeps
those inside the kinematic boundary, so **you get fewer than `size` points**
(about 68 % here). `unfiltered_sample` returns the box sample before
filtering, and `filter` / `inside` apply the boundary to any array.

### Accept-reject toys

Pass `maximum` to add a third column, uniform in `[0, maximum)`, which serves
as the accept-reject variable:

```python
def density(m2ab, m2bc):          # any non-negative model, vectorised
    return 1 + 0.5 * np.cos(4 * m2ab)

cand = phsp.uniform_sample(500_000, maximum=1.5, rng=rng)
toy = cand[cand[:, 2] < density(cand[:, 0], cand[:, 1])][:, :2]
```

`maximum` must be at least the maximum of the density over the phase space.

### Grids for normalisation

`rectangular_grid_sample(n_ab, n_bc, space_to_sample=...)` returns a regular
grid of points inside the phase space, uniform in `"DP"` $(m^2_{AB}, m^2_{BC})$,
`"linDP"` $(m_{AB}, m_{BC})$, or `"sqDP"` (the square Dalitz plot). The points
are always returned as $(m^2_{AB}, m^2_{BC})$. For the non-`"DP"` grids,
weight each point by the matching Jacobian (`invariant_mass_jacobian` or
`square_dalitz_plot_jacobian`) when you integrate.

## Variables

| Method | Returns |
|---|---|
| `m2ab`, `m2bc`, `m2ac` | the squared invariant masses |
| `cos_helicity_ab`, `cos_helicity_bc`, `cos_helicity_ac` | cosine of the helicity angle of each two-body resonance |
| `m_prime_ac`, `theta_prime_ac` (and `_ab`, `_bc`) | square-Dalitz-plot coordinates, both in $[0, 1]$ |
| `from_square_dalitz_plot(mp, thp)` | back to $(m^2_{AB}, m^2_{BC})$ |
| `final_state_momenta(m2ab, m2bc)` | 4-momenta `(p4a, p4b, p4c)` of A, B, C in the D rest frame (decay in the x-z plane, A along z); each is an array with `(px, py, pz, E)` on the last axis |
| `from_vectors(m2ab, m2bc)` | stack two columns into a phase-space array |

The **square Dalitz plot** maps the curved boundary onto the unit square and
spreads out the edges, where resonances often sit. It is a better space for
binning and for efficiency maps near the boundary.

## Decay time and combined spaces

```python
from analysis_helpers.phasespace import DecayTimePhaseSpace, CombinedPhaseSpace

tphsp = DecayTimePhaseSpace(tau=0.41, tmin=0.2, tmax=5.0)  # exponential in t, truncated
full = CombinedPhaseSpace(phsp, tphsp)                     # columns: m2ab, m2bc, t

s = full.uniform_sample(10_000, rng=rng)
dalitz_part, time_part = full.data1(s), full.data2(s)
```

Despite the name, `DecayTimePhaseSpace.uniform_sample` draws times from the
**exponential** $e^{-t/\tau}$ truncated to $(t_\text{min}, t_\text{max})$,
which is the natural proposal distribution for time-dependent toys. Every
generated point is inside, so you get exactly `size` points.
`CombinedPhaseSpace` takes the Cartesian product of any two phase spaces.

## Kinematic limits without sampling

```python
from analysis_helpers.dalitz import DalitzKinematics, two_body_momentum

dk = DalitzKinematics(mD, [mK, mpi, mpi])   # daughters are indexed 0, 1, 2
dk.m_sq_min([0, 1]), dk.m_sq_max([0, 1])    # (0.401, 2.977): range of m2(K pi)
x, y_low, y_high = dk.contour([0, 1], num_points=200)   # boundary curve

two_body_momentum(mD, mK, mpi)              # p* of D -> K pi, vectorised
```

`plot_dalitz(..., masses=[mD, mA, mB, mC], boundary=True)` draws the
boundary for you (see [Plotting](plotting.md#dalitz-plots)).
The [Dalitz plot notebook](../notebooks/dalitz_plot.ipynb) has a complete
example.
