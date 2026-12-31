# Copyright 2026 the LASSAN team
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from functools import cached_property

import matplotlib
import numpy as np
from aptapy.plotting import AbstractPlottable, plt, setup_axes
from matplotlib.colors import LogNorm
from scipy.integrate import cumulative_trapezoid, trapezoid, simpson
from scipy.interpolate import RectBivariateSpline
from scipy.special import ndtr
from scipy.stats import norm

from ._typing import ArrayLike

# These need to be moved to a different module.
ENERGY_MIN = 30.
ENERGY_MAX = 300000.



class EnergyDispersion(AbstractPlottable):

    """Class describing the energy dispersion.

    Given the large dynamic range, we decided to parametrize the energy dispersion
    in terms of the migration ratio r between the measured and the true energy.
    This will make it easier to interpolate across different energies, because
    the shape of the distribution is more stable in terms of r than in terms of E.

    Arguments
    ---------
    energy_nodes : ArrayLike
        The energy nodes (in keV) at which the energy dispersion is defined.

    ratio_nodes : ArrayLike
        The migration ratio nodes at which the energy dispersion is defined.

    pdf_matrix : ArrayLike
        The probability density function of the migration ratio at the given energy
        nodes. In principle, if the ratio nodes are chosen correctly, the pdf
        should be normalized to unity within each row, although this is not strictly
        enforced, and we normalize to unity the cdf at each energy before we invert
        it. (This means that any part of the pdf that is outside the range of the
        ratio nodes will be ignored.)
    """

    xlabel = "Migration ratio"
    ylabel = "Energy [keV]"
    zlabel = "pdf"

    def __init__(self, energy_nodes: ArrayLike, ratio_nodes: ArrayLike,
                 pdf_matrix: ArrayLike) -> None:
        """Constructor.
        """
        self._energy_nodes = np.asarray(energy_nodes, dtype=float)
        self._ratio_nodes = np.asarray(ratio_nodes, dtype=float)
        self._pdf_matrix = np.asarray(pdf_matrix, dtype=float)
        # Some basic sanity checks on the inputs.
        if self._energy_nodes.ndim != 1 or self._energy_nodes.size < 2:
            raise ValueError("Invalid energy nodes")
        if self._ratio_nodes.ndim != 1 or self._ratio_nodes.size < 3:
            raise ValueError("Invalid migration nodes")
        if not np.all(np.isfinite(self._energy_nodes) & (self._energy_nodes > 0.)):
            raise ValueError("Energies must be finite and positive")
        if not np.all(np.isfinite(self._ratio_nodes) & (self._ratio_nodes >= 0.)):
            raise ValueError("Migration ratios must be finite and nonnegative")
        if not np.all(np.diff(self._energy_nodes) > 0.):
            raise ValueError("Energies must be strictly increasing")
        if not np.all(np.diff(self._ratio_nodes) > 0.):
            raise ValueError("Migration ratios must be strictly increasing")
        if self._pdf_matrix.shape != (self._energy_nodes.size, self._ratio_nodes.size):
            raise ValueError("Inconsistent PDF dimensions")
        if not np.all(np.isfinite(self._pdf_matrix) & (self._pdf_matrix >= 0.)):
            raise ValueError("Invalid probability density")
        # Interpolate in log-log...
        x = np.log(self._energy_nodes)
        y = self._ratio_nodes
        # ...but need to be careful with the zeros.
        z = np.log(np.maximum(self._pdf_matrix, np.finfo(float).tiny))
        # And now the interpolation. Note that we use linear interpolation in energy
        # and quadratic in ratio (for a gaussian this is exact to machine precision).
        self._interpolator = RectBivariateSpline(x, y, z, kx=1, ky=2)

    @staticmethod
    def default_resolution(energy: ArrayLike, pivot_energy: float = 662,
                           stochastic: float = 0.03, constant: float = 0.01) -> ArrayLike:
        """Simple parametrization of the energy resolution as function of the energy.

        This can in turn be used to construct a Gaussian energy dispersion using
        the from_gaussian() class method.

        Note the constant term is added in quadrature at all energies, so that
        the actual resolution at the pivot energy is, in general, larger than the
        stochastic term. We deemed this behavior more intuitive than the alternative
        of subtracting the constant term, which would affect the behavior at low
        energies.

        Arguments
        ---------
        energy : array-like
            True photon energies in keV.

        pivot_energy : float
            The pivot energy (in keV) at which the stochastic term is defined.

        stochastic : float
            The stochastic term of the (1-sigma) energy resolution at the pivot energy.

        constant : float
            The constant term of the (1-sigma) energy resolution.

        Returns
        -------
        ArrayLike
            The total (1-sigma) energy resolution at the given energies.
        """
        energy = np.asarray(energy, dtype=float)
        # Note the parametrization is such that the value of the resolution at the pivot energy
        # is exactly equal to the input resolution.
        sigma = np.sqrt(stochastic**2. * pivot_energy / energy + constant**2.)
        return sigma

    @classmethod
    def from_gaussian(cls, pivot_energy: float = 662, resolution: float = 0.03,
                      constant: float = 0.01) -> "EnergyDispersion":
        """Construct an energy dispersion from a simple Gaussian parametrization.

        Here we assume that the energy resolution is given by a quadratic sum of
        a stochastic term and a constant term, and that the energy dispersion is Gaussian.

        Arguments
        ---------
        pivot_energy : float
            The pivot energy (in keV) at which the stochastic term is defined.

        resolution : float
            The stochastic term of the (1-sigma) energy resolution at the pivot energy.

        constant : float
            The constant term of the (1-sigma) energy resolution.
        """
        energy = np.geomspace(ENERGY_MIN, ENERGY_MAX, 501)
        # Here a small trick to emphasize the sampling of the core of the distribution.
        x = np.linspace(-1., 1., 501)
        ratio = 1. + np.sinh(5. * x) / np.sinh(5.)
        sigma = cls.default_resolution(energy, pivot_energy, resolution, constant)
        pdf = norm.pdf(ratio[None, :], loc=1., scale=sigma[:, None])
        return cls(energy, ratio, pdf)

    def __call__(self, E: ArrayLike, r: ArrayLike) -> ArrayLike:
        """Evaluate the energy dispersion at the given energy and migration ratio.
        """
        E = np.asarray(E, dtype=float)
        r = np.asarray(r, dtype=float)
        return np.exp(self._interpolator.ev(np.log(E), r))

    def _render(self, axes: matplotlib.axes.Axes, **kwargs) -> None:
        """Overloaded method necessary for the AbstractPlottable aptapy interface.

        Arguments
        ---------
        axes : matplotlib.axes.Axes
            The axes to plot on.

        kwargs : keyword arguments
            Additional keyword arguments.
        """
        kwargs.setdefault("shading", "gouraud")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm(vmin=1e-4))
        args = self._ratio_nodes, self._energy_nodes, self._pdf_matrix
        mesh = axes.pcolormesh(*args, **kwargs)
        setup_axes(axes, logy=True)
        plt.colorbar(mesh, ax=axes, label=self.zlabel)

    @cached_property
    def _cdf_matrix(self) -> np.ndarray:
        """Conditional cumulative distribution of the migration ratio.

        This is computed by integrating the pdf along the migration ratio axis,
        and then normalizing to unity at each energy node.
        """
        cdf = cumulative_trapezoid(self._pdf_matrix, self._ratio_nodes,
                                   axis=1, initial=0.)
        if np.any(cdf[:, -1] <= 0.):
            raise ValueError("Cannot normalize a zero-integral pdf")
        return cdf / cdf[:, -1, None]

    @cached_property
    def _ppf(self) -> RectBivariateSpline:
        """Conditional migration percent point function in Gaussian coordinates.

        For each true photon energy E, the percent point function (ppf) is the
        inverse of the cumulative distribution function (cdf) of the migration
        ratio r = E_meas / E.

        Rather than tabulating the ppf directly as a function of the cumulative
        probability u, we introduce the change of variable u = Phi(z), where Phi
        is the cdf of the standard normal distribution. The resulting function

            G(E, z) = F_E^{-1}(Phi(z))

        is tabulated on a rectangular grid in log(E) and z, and interpolated
        bilinearly. Here F_E is the conditional cdf of the migration ratio at
        true energy E.

        This parametrization provides finer sampling of the probability tails
        and is particularly convenient for approximately Gaussian responses.
        In the Gaussian limit, G(E, z) is linear in z at any fixed energy.

        The inverse cdf is calculated independently at each original energy
        node by linear interpolation of the tabulated cumulative probabilities.
        The resulting bivariate spline is constructed lazily and cached for
        subsequent calls to smear().

        Returns
        -------
        RectBivariateSpline
            Bivariate interpolator returning the migration ratio as a function
            of the natural logarithm of the true energy in keV and the standard
            normal quantile coordinate z.

        Notes
        -----
        The interpolation domain in z extends from -7 to +7, corresponding to
        cumulative probabilities between approximately 1.28e-12 and
        1 - 1.28e-12.

        Interpolation between neighboring energy nodes is performed in quantile
        space. A Gaussian reference distribution is used solely to parametrize
        the ppf, without assuming that the migration distribution is Gaussian.
        """
        z = np.linspace(-7., 7., 1001)
        # Note the gaussian transformation of the cumulative probabilities,
        # which is coupled to the inverse transformation used in smear().
        u = ndtr(z)
        r = np.empty((len(self._energy_nodes), len(u)))
        for i, cdf in enumerate(self._cdf_matrix):
            # There is a small numerica catch, here, in that np.interp() expects
            # the x-coordinates to be strictly increasing, while we know that the
            # cdf is constant at the edges of the ratio range. This should not
            # be a problem as long as the cdf is strictly increasing in the central
            # region, but worth keeping this in mind.
            r[i] = np.interp(u, cdf, self._ratio_nodes)
        return RectBivariateSpline(np.log(self._energy_nodes), z, r, kx=1, ky=1)

    def smear(self, E: ArrayLike, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample measured photon energies from the energy dispersion.

        For each input photon, draw a migration ratio from the conditional
        distribution at the corresponding true energy and multiply the true
        energy by the sampled ratio.

        Sampling is performed by inverse transform using the precomputed
        conditional ppf in Gaussian coordinates. Given a standard normal random
        variate z, the measured energy is calculated as

            E_meas = E * G(E, z)

        where G is the interpolated migration ppf. Since Phi(z) is uniformly
        distributed over the unit interval, this procedure samples the desired
        conditional migration distribution, up to interpolation errors.

        Arguments
        ---------
        E : array-like
            True photon energies in keV. All energies should be positive and
            within the tabulated energy range.

        rng : numpy.random.Generator, optional
            Random number generator used to sample the migration ratios.
            If None, a new generator is initialized using numpy.random.default_rng().

        Returns
        -------
        ndarray
            Measured photon energies in keV, with the same shape as the input
            energies.
        """
        if rng is None:
            rng = np.random.default_rng()
        E = np.asarray(E, dtype=float)
        # Note we are using a standard normal variate (as opposed to a uniform
        # random variate) to evaluate the ppf. This is coupled to the ndtr
        # transformation used to parametrize the ppf.
        z = rng.standard_normal(E.shape)
        return E * self._ppf.ev(np.log(E), z)
