# Track and vertex kinematics

`analysis_helpers.kinematics` computes the quantities you need when you
re-derive selection variables from ntuple branches. Every function accepts
scalars or arrays (NumPy, awkward, pandas), so one call handles a whole
column.

The functions take momentum components and positions in whatever consistent
units your ntuple uses (MeV and mm at LHCb). The exception is `ctau`, which
documents its units.

## Momentum and direction

```python
from analysis_helpers import kinematics as kin

p   = kin.momentum(df.PX, df.PY, df.PZ)
pt  = kin.pt(df.PX, df.PY)
eta = kin.pseudorapidity(df.PX, df.PY, df.PZ)
phi = kin.phi(df.PX, df.PY, df.PZ)
m   = kin.mass(df.PX, df.PY, df.PZ, df.PE)   # invariant mass from the 4-momentum
tx  = kin.slope(df.PX, df.PZ)                # track slope dx/dz
```

These use [scikit-hep `vector`](https://vector.readthedocs.io) internally.

## Vertex quantities

| Function | Computes | Typical use |
|---|---|---|
| [`ip_all(a, n, p)`][analysis_helpers.kinematics.ip_all] | distance of point **p** from the line through **a** with direction **n** | impact parameter of a track with respect to a primary vertex |
| [`doca(...)`][analysis_helpers.kinematics.doca] | distance of closest approach between two lines, each given by a point and slopes $(t_x, t_y)$ | do two tracks come from a common vertex? |
| [`dira(P, V, PV)`][analysis_helpers.kinematics.dira] | cosine of the angle between the momentum **P** and the flight direction **V** − **PV** | does a candidate point back to its primary vertex? (≈ 1 for true decays) |
| [`opening_angle(P1, P2)`][analysis_helpers.kinematics.opening_angle] | angle between two 3-vectors | clone or ghost rejection, collinear pairs |
| [`distance(x0, y0, z0, x1, y1, z1)`][analysis_helpers.kinematics.distance] | Euclidean distance | flight distance |

```python
d = kin.dira(df.D0_PX, df.D0_PY, df.D0_PZ,
             df.D0_ENDVERTEX_X, df.D0_ENDVERTEX_Y, df.D0_ENDVERTEX_Z,
             df.D0_OWNPV_X, df.D0_OWNPV_Y, df.D0_OWNPV_Z)
```

## Decay time

```python
L = kin.distance(pv_x, pv_y, pv_z, sv_x, sv_y, sv_z)   # mm
ct = kin.ctau(L, m=1864.84, p=p)                       # c·t in mm, from L·m/p
ct0 = kin.ctau_from_tau(0.410e-3)                      # cτ in mm from τ in ns (D0: ~0.123 mm)
```

## Energies in a sub-system rest frame

[`estar2`][analysis_helpers.kinematics.estar2] and
[`estar3`][analysis_helpers.kinematics.estar3] give the energy of a daughter
in the rest frame of a two-body sub-system, as needed for Dalitz-plot
boundaries. For Dalitz kinematics in general, see
[Dalitz plots and phase space](phase-space.md).

The [kinematics quick-start notebook](../notebooks/kinematics_quickstart.ipynb)
runs through all of these with scalar and vectorised inputs.
