"""Pure-NumPy phase-space helpers.

Adapted from (TensorFlow originals):
  DecayTimePhaseSpace:
    https://github.com/cpviolation/tfa_examples/blob/main/develtfa/decaytime_phasespace.py
  CombinedPhaseSpace:
    https://github.com/cpviolation/AmpliTF/blob/master/amplitf/phasespace/combined_phasespace.py
"""

import numpy as np

from .dalitz import cos_helicity_angle_dalitz, lorentz_vector, two_body_momentum, vector

__all__ = ["DalitzPhaseSpace", "DecayTimePhaseSpace", "CombinedPhaseSpace"]


class DalitzPhaseSpace:
    """Dalitz plot (2D) phase space for the 3-body decay D->ABC.

    Points are arrays whose last axis holds ``(m2ab, m2bc)``, the squared invariant
    masses of the AB and BC combinations.
    """

    def __init__(
        self,
        ma,
        mb,
        mc,
        md,
        mabrange=None,
        mbcrange=None,
        macrange=None,
        symmetric=False,
    ):
        """Define the phase space.

        Args:
            ma: Mass of particle A.
            mb: Mass of particle B.
            mc: Mass of particle C.
            md: Mass of the decaying (mother) particle D.
            mabrange: Optional (min, max) range of the AB invariant mass (not squared)
                restricting the phase space.
            mbcrange: Optional (min, max) range of the BC invariant mass (not squared).
            macrange: Optional (min, max) range of the AC invariant mass (not squared).
            symmetric: If True, restrict to the region ``m2bc > m2ab`` (for decays with
                two identical particles).
        """
        self.ma = ma
        self.mb = mb
        self.mc = mc
        self.md = md
        self.ma2 = ma * ma
        self.mb2 = mb * mb
        self.mc2 = mc * mc
        self.md2 = md * md
        self.msqsum = self.md2 + self.ma2 + self.mb2 + self.mc2
        self.minab = (ma + mb) ** 2
        self.maxab = (md - mc) ** 2
        self.minbc = (mb + mc) ** 2
        self.maxbc = (md - ma) ** 2
        self.minac = (ma + mc) ** 2
        self.maxac = (md - mb) ** 2
        self.macrange = macrange
        self.symmetric = symmetric
        self.min_mprimeac = 0.0
        self.max_mprimeac = 1.0
        self.min_thprimeac = 0.0
        self.max_thprimeac = 1.0
        if self.symmetric:
            self.max_thprimeac = 0.5
        if mabrange:
            if mabrange[1] ** 2 < self.maxab:
                self.maxab = mabrange[1] ** 2
            if mabrange[0] ** 2 > self.minab:
                self.minab = mabrange[0] ** 2
        if mbcrange:
            if mbcrange[1] ** 2 < self.maxbc:
                self.maxbc = mbcrange[1] ** 2
            if mbcrange[0] ** 2 > self.minbc:
                self.minbc = mbcrange[0] ** 2


    def inside(self, x):
        """Check which points are inside the phase space.

        Args:
            x: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            Boolean array, True for the points inside the (possibly restricted) phase space.
        """
        # points far outside the physical region can produce NaN in the square
        # roots below; NaN compares False, so they are correctly rejected.
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._inside(x)

    def _inside(self, x):
        m2ab = self.m2ab(x)
        m2bc = self.m2bc(x)
        mab = np.sqrt(m2ab)

        inside = np.logical_and(
            np.logical_and(np.greater(m2ab, self.minab), np.less(m2ab, self.maxab)),
            np.logical_and(np.greater(m2bc, self.minbc), np.less(m2bc, self.maxbc)),
        )

        if self.macrange:
            m2ac = self.msqsum - m2ab - m2bc
            inside = np.logical_and(
                inside,
                np.logical_and(
                    np.greater(m2ac, self.macrange[0] ** 2),
                    np.less(m2ac, self.macrange[1] ** 2),
                ),
            )

        if self.symmetric:
            inside = np.logical_and(inside, np.greater(m2bc, m2ab))

        eb = (m2ab - self.ma2 + self.mb2) / 2.0 / mab
        ec = (self.md2 - m2ab - self.mc2) / 2.0 / mab
        p2b = eb ** 2 - self.mb2
        p2c = ec ** 2 - self.mc2
        inside = np.logical_and(
            inside, np.logical_and(np.greater(p2c, 0), np.greater(p2b, 0))
        )
        pb = np.sqrt(p2b)
        pc = np.sqrt(p2c)
        e2bc = (eb + ec) ** 2
        m2bc_max = e2bc - (pb - pc) ** 2
        m2bc_min = e2bc - (pb + pc) ** 2
        return np.logical_and(
            inside, np.logical_and(np.greater(m2bc, m2bc_min), np.less(m2bc, m2bc_max))
        )

    
    def filter(self, x):
        """Keep only the points that are inside the phase space.

        Args:
            x: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            The subset of ``x`` inside the phase space.
        """
        return x[self.inside(x)]

    #
    def unfiltered_sample(self, size, maximum=None, rng=None):
        """Return a uniform sample of points in the bounding box of the phase space.

        Args:
            size: Number of _initial_ points to generate. Not all of them will fall into
                the phase space, so the number of points returned can be smaller.
            maximum: If given, add a 3rd column to the generated array holding a uniform
                number from 0 to ``maximum`` (majorant for accept-reject toy MC).
            rng: Optional numpy Generator for reproducible samples. Defaults to the
                global ``np.random`` state.

        Returns:
            Array of shape (size, 2), or (size, 3) if ``maximum`` is given.
        """
        rng = np.random if rng is None else rng
        v = [
            rng.uniform(self.minab, self.maxab, size),
            rng.uniform(self.minbc, self.maxbc, size),
        ]

        if maximum is not None:
            v += [rng.uniform(0.0, maximum, size)]
        return np.stack(v, axis=1)

    #
    def uniform_sample(self, size, maximum=None, rng=None):
        """Generate a uniform sample of points within the phase space.

        Args:
            size: Number of _initial_ points to generate. Not all of them will fall into
                the phase space, so the number of points returned is smaller.
            maximum: If given, add a 3rd column holding a uniform number from 0 to
                ``maximum`` (majorant for accept-reject toy MC).
            rng: Optional numpy Generator (see :meth:`unfiltered_sample`).

        Returns:
            Array of points inside the phase space, generated immediately with NumPy.
        """
        return self.filter(self.unfiltered_sample(size, maximum, rng))

    
    def rectangular_grid_sample(self, size_ab, size_bc, space_to_sample="DP"):
        """Create a sample in the form of a rectangular grid of points within the phase space.

        Useful for normalisation.

        Args:
            size_ab: Number of grid nodes in the m2ab range.
            size_bc: Number of grid nodes in the m2bc range.
            space_to_sample: Space in which the grid is uniform. All options return
                Dalitz plot variables (m2ab, m2bc).

                - ``'DP'``: uniform in (m2ab, m2bc).
                - ``'linDP'``: uniform in (mab, mbc).
                - ``'sqDP'``: uniform in the square Dalitz plot (mPrimeAC, thPrimeAC).

        Returns:
            Array of grid points inside the phase space.
        """
        size = size_ab * size_bc
        grid_ab, grid_bc = np.meshgrid(
            np.arange(size_ab), np.arange(size_bc), indexing="ij"
        )
        if space_to_sample == "linDP":
            vab = (
                grid_ab
                * (np.sqrt(self.maxab) - np.sqrt(self.minab))
                / float(size_ab)
                + np.sqrt(self.minab)
            ) ** 2.0
            vbc = (
                grid_bc
                * (np.sqrt(self.maxbc) - np.sqrt(self.minbc))
                / float(size_bc)
                + np.sqrt(self.minbc)
            ) ** 2.0
            v = [vab.reshape(size).astype("d"), vbc.reshape(size).astype("d")]
            dlz = np.stack(v, axis=1)
        elif space_to_sample == "sqDP":
            x = np.linspace(self.min_mprimeac, self.max_mprimeac, size_ab)[1:-1]
            y = np.linspace(self.min_thprimeac, self.max_thprimeac, size_bc)[1:-1]
            mprimeac, thprimeac = np.meshgrid(x, y, indexing="ij")
            dlz = self.from_square_dalitz_plot(
                mprimeac.flatten().astype("d"), thprimeac.flatten().astype("d")
            )
        else:
            vab = (
                grid_ab
                * (self.maxab - self.minab)
                / float(size_ab)
                + self.minab
            )
            vbc = (
                grid_bc
                * (self.maxbc - self.minbc)
                / float(size_bc)
                + self.minbc
            )
            v = [vab.reshape(size).astype("d"), vbc.reshape(size).astype("d")]
            dlz = np.stack(v, axis=1)

        return self.filter(dlz)

    
    def m2ab(self, sample):
        """Return the m2ab variable for the input sample.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            The squared invariant mass of the AB combination.
        """
        return sample[..., 0]

    
    def m2bc(self, sample):
        """Return the m2bc variable for the input sample.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            The squared invariant mass of the BC combination.
        """
        return sample[..., 1]

    
    def m2ac(self, sample):
        """Return the m2ac variable for the input sample, computed from m2ab and m2bc.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            The squared invariant mass of the AC combination.
        """
        return self.msqsum - self.m2ab(sample) - self.m2bc(sample)

    
    def cos_helicity_ab(self, sample):
        """Calculate the cosine of the helicity angle of the AB resonance.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            cos(helicity angle) of the AB combination.
        """
        return cos_helicity_angle_dalitz(
            self.m2ab(sample), self.m2bc(sample), self.md, self.ma, self.mb, self.mc
        )

    
    def cos_helicity_bc(self, sample):
        """Calculate the cosine of the helicity angle of the BC resonance.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            cos(helicity angle) of the BC combination.
        """
        return cos_helicity_angle_dalitz(
            self.m2bc(sample), self.m2ac(sample), self.md, self.mb, self.mc, self.ma
        )

    
    def cos_helicity_ac(self, sample):
        """Calculate the cosine of the helicity angle of the AC resonance.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            cos(helicity angle) of the AC combination.
        """
        return cos_helicity_angle_dalitz(
            self.m2ac(sample), self.m2ab(sample), self.md, self.mc, self.ma, self.mb
        )

    
    def m_prime_ac(self, sample):
        """Square Dalitz plot variable m' in the AC frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            m' = arccos(2 (mAC - mAC_min) / (mAC_max - mAC_min) - 1) / pi, in [0, 1].
        """
        mac = np.sqrt(self.m2ac(sample))
        return (
            np.arccos(
                2
                * (mac - np.sqrt(self.minac))
                / (np.sqrt(self.maxac) - np.sqrt(self.minac))
                - 1.0
            )
            / np.pi
        )

    
    def theta_prime_ac(self, sample):
        """Square Dalitz plot variable theta' in the AC frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            theta' = arccos(cos_helicity_ac) / pi, in [0, 1].
        """
        return np.arccos(self.cos_helicity_ac(sample)) / np.pi

    
    def m_prime_ab(self, sample):
        """Square Dalitz plot variable m' in the AB frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            m' = arccos(2 (mAB - mAB_min) / (mAB_max - mAB_min) - 1) / pi, in [0, 1].
        """
        mab = np.sqrt(self.m2ab(sample))
        return (
            np.arccos(
                2
                * (mab - np.sqrt(self.minab))
                / (np.sqrt(self.maxab) - np.sqrt(self.minab))
                - 1.0
            )
            / np.pi
        )

    
    def from_square_dalitz_plot(self, mprimeac, thprimeac):
        """Convert square Dalitz plot variables to ``(m2ab, m2bc)``.

        Do not pass the square Dalitz plot corner points, as they lie outside the phase space.

        Args:
            mprimeac: Square Dalitz plot variable m' (AC frame).
            thprimeac: Square Dalitz plot variable theta' (AC frame).

        Returns:
            Array of shape (N, 2) with columns ``(m2ab, m2bc)``.
        """
        m2AC = (
            0.25
            * (
                self.maxac ** 0.5 * np.cos(np.pi * mprimeac)
                + self.maxac ** 0.5
                - self.minac ** 0.5 * np.cos(np.pi * mprimeac)
                + self.minac ** 0.5
            )
            ** 2
        )
        m2AB = (
            0.5
            * (
                -(m2AC ** 2)
                + m2AC * self.ma ** 2
                + m2AC * self.mb ** 2
                + m2AC * self.mc ** 2
                + m2AC * self.md ** 2
                - m2AC
                * np.sqrt(
                    (
                        m2AC * (m2AC - 2.0 * self.ma ** 2 - 2.0 * self.mc ** 2)
                        + self.ma ** 4
                        - 2.0 * self.ma ** 2 * self.mc ** 2
                        + self.mc ** 4
                    )
                    / m2AC
                )
                * np.sqrt(
                    (
                        m2AC * (m2AC - 2.0 * self.mb ** 2 - 2.0 * self.md ** 2)
                        + self.mb ** 4
                        - 2.0 * self.mb ** 2 * self.md ** 2
                        + self.md ** 4
                    )
                    / m2AC
                )
                * np.cos(np.pi * thprimeac)
                - self.ma ** 2 * self.mb ** 2
                + self.ma ** 2 * self.md ** 2
                + self.mb ** 2 * self.mc ** 2
                - self.mc ** 2 * self.md ** 2
            )
            / m2AC
        )
        m2BC = self.msqsum - m2AC - m2AB
        return np.stack([m2AB, m2BC], axis=1)

    
    def square_dalitz_plot_jacobian(self, sample):
        """Jacobian determinant of the transformation to the square Dalitz plot.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            |J| in dm2ab dm2bc -> |J| dm' dtheta', with m' and theta' defined in the AC frame.
        """
        mPrime = self.m_prime_ac(sample)
        thPrime = self.theta_prime_ac(sample)

        diff_AC = np.sqrt(self.maxac) - np.sqrt(self.minac)
        mAC = 0.5 * diff_AC * (1.0 + np.cos(np.pi * mPrime)) + np.sqrt(self.minac)
        mACSq = mAC * mAC

        eAcmsAC = (
            0.5 * (mACSq - self.mc2 + self.ma2) / mAC
        )
        eBcmsAC = (
            0.5 * (self.md2 - mACSq - self.mb2) / mAC
        )

        pAcmsAC = np.sqrt(eAcmsAC ** 2.0 - self.ma2)
        pBcmsAC = np.sqrt(eBcmsAC ** 2.0 - self.mb2)

        deriv1 = np.pi * 0.5 * diff_AC * np.sin(np.pi * mPrime)
        deriv2 = np.pi * np.sin(np.pi * thPrime)

        return 4.0 * pAcmsAC * pBcmsAC * mAC * deriv1 * deriv2

    
    def invariant_mass_jacobian(self, sample):
        """Jacobian determinant of the transformation from squared to plain invariant masses.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            |J| = 4 mAB mBC, in dm2ab dm2bc -> |J| dmAB dmBC.
        """
        return 4.0 * np.sqrt(self.m2ab(sample)) * np.sqrt(self.m2bc(sample))

    
    def theta_prime_ab(self, sample):
        """Square Dalitz plot variable theta' in the AB frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            theta' = arccos(-cos_helicity_ab) / pi, in [0, 1].
        """
        return np.arccos(-self.cos_helicity_ab(sample)) / np.pi

    
    def m_prime_bc(self, sample):
        """Square Dalitz plot variable m' in the BC frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            m' = arccos(2 (mBC - mBC_min) / (mBC_max - mBC_min) - 1) / pi, in [0, 1].
        """
        mbc = np.sqrt(self.m2bc(sample))
        return (
            np.arccos(
                2
                * (mbc - np.sqrt(self.minbc))
                / (np.sqrt(self.maxbc) - np.sqrt(self.minbc))
                - 1.0
            )
            / np.pi
        )

    
    def theta_prime_bc(self, sample):
        """Square Dalitz plot variable theta' in the BC frame.

        Args:
            sample: Array whose last axis holds ``(m2ab, m2bc)``.

        Returns:
            theta' = arccos(-cos_helicity_bc) / pi, in [0, 1].
        """
        return np.arccos(-self.cos_helicity_bc(sample)) / np.pi

    
    def from_vectors(self, m2ab, m2bc):
        """Create a Dalitz plot array from two vectors of variables.

        Args:
            m2ab: Squared invariant masses of the AB combination.
            m2bc: Squared invariant masses of the BC combination.

        Returns:
            Array of shape (N, 2) with columns ``(m2ab, m2bc)``.
        """
        return np.stack([m2ab, m2bc], axis=1)

    
    def final_state_momenta(self, m2ab, m2bc):
        """Calculate the 4-momenta of the final-state tracks in a given reference frame.

        The decay is in the x-z plane and particle A moves along the z axis.

        Args:
            m2ab: Squared invariant mass of the AB combination.
            m2bc: Squared invariant mass of the BC combination.

        Returns:
            Tuple ``(p4a, p4b, p4c)`` of Lorentz vectors (spatial components, then energy).
        """

        m2ac = self.msqsum - m2ab - m2bc

        p_a = two_body_momentum(self.md, self.ma, np.sqrt(m2bc))
        p_b = two_body_momentum(self.md, self.mb, np.sqrt(m2ac))
        p_c = two_body_momentum(self.md, self.mc, np.sqrt(m2ab))

        cos_theta_b = (p_a * p_a + p_b * p_b - p_c * p_c) / (2.0 * p_a * p_b)
        cos_theta_c = (p_a * p_a + p_c * p_c - p_b * p_b) / (2.0 * p_a * p_c)

        p4a = lorentz_vector(
            vector(np.zeros_like(p_a), np.zeros_like(p_a), p_a),
            np.sqrt(p_a ** 2 + self.ma2),
        )
        p4b = lorentz_vector(
            vector(
                p_b * np.sqrt(1.0 - cos_theta_b ** 2),
                np.zeros_like(p_b),
                -p_b * cos_theta_b,
            ),
            np.sqrt(p_b ** 2 + self.mb2),
        )
        p4c = lorentz_vector(
            vector(
                -p_c * np.sqrt(1.0 - cos_theta_c ** 2),
                np.zeros_like(p_c),
                -p_c * cos_theta_c,
            ),
            np.sqrt(p_c ** 2 + self.mc2),
        )
        return (p4a, p4b, p4c)

    def dimensionality(self):
        """Return the dimensionality of the phase space (2)."""
        return 2

    def bounds(self) :
        """Return the bounding box of the phase space.

        Returns:
            List ``[(minab, maxab), (minbc, maxbc)]`` of squared-mass ranges.
        """
        return [(self.minab, self.maxab), (self.minbc, self.maxbc)]


class DecayTimePhaseSpace:
    """1-D decay-time phase space.

    Generates decay times t drawn from an exponential distribution with
    lifetime ``tau``, optionally truncated to ``tmin < t < tmax``.

    Truncation is applied analytically in the sampler (truncated inverse CDF),
    so no generated point is rejected, however tight the window is.
    """

    def __init__(self, tau: float = 1.0, tmin: float = 0.0, tmax: float = float("inf")):
        """Define the decay-time phase space.

        Args:
            tau: Lifetime of the exponential distribution.
            tmin: Lower edge of the decay-time window.
            tmax: Upper edge of the decay-time window (may be infinite).

        Raises:
            ValueError: if ``0 <= tmin < tmax`` does not hold.
        """
        if not 0.0 <= tmin < tmax:
            raise ValueError("Require 0 <= tmin < tmax")
        self.tau = tau
        self.tmin = tmin
        self.tmax = tmax

    # ------------------------------------------------------------------
    def dimensionality(self) -> int:
        """Return the dimensionality of the phase space (1)."""
        return 1

    def bounds(self):
        """Return the bounding box of the phase space.

        Returns:
            List ``[(tmin, tmax)]``.
        """
        return [(self.tmin, self.tmax)]

    # ------------------------------------------------------------------
    def inside(self, x: np.ndarray) -> np.ndarray:
        """Boolean mask: True where ``tmin < t < tmax``.

        Args:
            x: Decay times, shape (N,) or (N, 1).

        Returns:
            Boolean array of shape (N,).
        """
        t = x[:, 0] if x.ndim == 2 else x
        return (t > self.tmin) & (t < self.tmax)

    def filter(self, x: np.ndarray) -> np.ndarray:
        """Keep only the points that are inside the phase space.

        Args:
            x: Array of decay times, shape (N,) or (N, 1).

        Returns:
            The subset of ``x`` with ``tmin < t < tmax``.
        """
        return x[self.inside(x)]

    # ------------------------------------------------------------------
    def unfiltered_sample(self, size: int, maximum=None, rng=None) -> np.ndarray:
        """Generate decay-time points.

        Decay times are drawn via the truncated inverse CDF
        ``t = tmin - tau * ln(1 - U * (1 - exp(-(tmax - tmin)/tau)))`` with
        ``U ~ Uniform(0, 1)``, which is exactly the exponential conditioned on
        ``tmin < t < tmax``.

        Args:
            size: Number of points to generate.
            maximum: If given, append a uniform(0, ``maximum``) column (majorant column
                for accept-reject MC).
            rng: Optional numpy Generator. Defaults to the global ``np.random`` state.

        Returns:
            Array of shape (size, 1), or (size, 2) if ``maximum`` is given.
        """
        rng = np.random if rng is None else rng
        u = rng.uniform(0.0, 1.0, size)
        span = -np.expm1(-(self.tmax - self.tmin) / self.tau)  # 1 if tmax=inf
        t = self.tmin - self.tau * np.log1p(-u * span)         # numerically stable
        cols = [t[:, np.newaxis]]
        if maximum is not None:
            cols.append(rng.uniform(0.0, maximum, (size, 1)))
        return np.concatenate(cols, axis=1)

    def uniform_sample(self, size: int, maximum=None, rng=None) -> np.ndarray:
        """Generate a filtered sample; all points satisfy ``tmin < t < tmax`` by construction.

        Args:
            size: Number of points to generate.
            maximum: If given, append a uniform(0, ``maximum``) column.
            rng: Optional numpy Generator.

        Returns:
            Array of shape (size, 1), or (size, 2) if ``maximum`` is given.
        """
        return self.filter(self.unfiltered_sample(size, maximum, rng))

    # ------------------------------------------------------------------
    def t(self, sample: np.ndarray) -> np.ndarray:
        """Extract the decay-time column.

        Args:
            sample: Array of shape (N,) or (N, 1).

        Returns:
            Array of shape (N,).
        """
        return sample[:, 0] if sample.ndim == 2 else sample


# ======================================================================

class CombinedPhaseSpace:
    """Cartesian (direct) product of two phase spaces.

    ``phsp1`` occupies the first ``phsp1.dimensionality()`` columns;
    ``phsp2`` occupies the remaining columns.
    """

    def __init__(self, phsp1, phsp2):
        """Combine two phase spaces.

        Args:
            phsp1: First phase space (occupies the first columns).
            phsp2: Second phase space (occupies the remaining columns).
        """
        self.phsp1 = phsp1
        self.phsp2 = phsp2

    # ------------------------------------------------------------------
    def dimensionality(self) -> int:
        """Return the sum of the dimensionalities of the two phase spaces."""
        return self.phsp1.dimensionality() + self.phsp2.dimensionality()

    def bounds(self):
        """Return the concatenated bounds of the two phase spaces.

        Returns:
            List of (min, max) tuples, ``phsp1`` first.
        """
        return self.phsp1.bounds() + self.phsp2.bounds()

    # ------------------------------------------------------------------
    def data1(self, x: np.ndarray) -> np.ndarray:
        """First phase-space slice (phsp1 columns)."""
        return x[..., : self.phsp1.dimensionality()]

    def data2(self, x: np.ndarray) -> np.ndarray:
        """Second phase-space slice (phsp2 columns)."""
        return x[..., self.phsp1.dimensionality():]

    # ------------------------------------------------------------------
    def inside(self, x: np.ndarray) -> np.ndarray:
        """Check which points are inside both phase spaces.

        Args:
            x: Array whose last axis holds the columns of ``phsp1`` followed by those of ``phsp2``.

        Returns:
            Boolean array, True where both components are inside their phase space.
        """
        return self.phsp1.inside(self.data1(x)) & self.phsp2.inside(self.data2(x))

    def filter(self, x: np.ndarray) -> np.ndarray:
        """Keep only the points that are inside both phase spaces.

        Args:
            x: Array whose last axis holds the columns of ``phsp1`` followed by those of ``phsp2``.

        Returns:
            The subset of ``x`` inside the combined phase space.
        """
        return x[self.inside(x)]

    # ------------------------------------------------------------------
    def unfiltered_sample(self, size: int, maximum=None, rng=None) -> np.ndarray:
        """Generate combined points.

        Args:
            size: Number of points to generate.
            maximum: Forwarded to ``phsp2`` (majorant column for accept-reject), consistently
                with the TF original.
            rng: Optional numpy Generator, forwarded to both phase spaces when given.

        Returns:
            Array with the columns of ``phsp1`` followed by those of ``phsp2``.
        """
        # only forward ``rng`` when given, so custom phase spaces without it keep working
        kw = {} if rng is None else {"rng": rng}
        s1 = self.phsp1.unfiltered_sample(size, **kw)          # (size, d1)
        s2 = self.phsp2.unfiltered_sample(size, maximum, **kw) # (size, d2[+1])
        if s1.ndim == 1:
            s1 = s1[:, np.newaxis]
        if s2.ndim == 1:
            s2 = s2[:, np.newaxis]
        return np.concatenate([s1, s2], axis=1)

    def uniform_sample(self, size: int, maximum=None, rng=None) -> np.ndarray:
        """Generate a filtered sample of combined points.

        Args:
            size: Number of initial points to generate.
            maximum: Forwarded to ``phsp2`` (majorant column for accept-reject).
            rng: Optional numpy Generator.

        Returns:
            Array of the generated points that fall inside the combined phase space.
        """
        return self.filter(self.unfiltered_sample(size, maximum, rng))