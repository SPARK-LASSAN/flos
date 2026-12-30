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
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RectBivariateSpline
from scipy.special import ndtr
from scipy.stats import norm

from ._typing import ArrayLike

# These need to be moved to a different module.
ENERGY_MIN = 30.
ENERGY_MAX = 300000.



class EnergyDispersion(AbstractPlottable):

    """Energy dispersion parametrized in terms of the migration ratio.
    """

    xlabel = "Migration ratio"
    ylabel = "Energy [keV]"
    zlabel = "PDF"

    def __init__(self, energy: ArrayLike, ratio: ArrayLike, pdf: ArrayLike) -> None:
        """Constructor.
        """
        self._energy = np.asarray(energy, dtype=float)
        self._ratio = np.asarray(ratio, dtype=float)
        self._pdf = np.asarray(pdf, dtype=float)
        # Interpolate in log-log, but need to be careful with the zeros.
        x = np.log(self._energy)
        y = self._ratio
        z = np.log(np.maximum(self._pdf, np.finfo(float).tiny))
        # And now the interpolation. Note that we use linear interpolation in energy
        # and quadratic in ratio (for a gaussian this is exact to machine precision).
        self._interpolator = RectBivariateSpline(x, y, z, kx=1, ky=2)

    @classmethod
    def from_gaussian(cls, pivot_energy: float = 662, resolution: float = 0.03,
                      constant: float = 0.01) -> "EnergyDispersion":
        """Construct an energy dispersion from a simple Gaussian parametrization.
        """
        energy = np.geomspace(ENERGY_MIN, ENERGY_MAX, 501)
        # Here a small trick to emphasize the sampling of the tails of the distribution.
        x = np.linspace(-1., 1., 501)
        ratio = 1. + np.sinh(5. * x) / np.sinh(5.)
        sigma = np.sqrt((resolution**2 - constant**2) * pivot_energy / energy + constant**2)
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
        mesh = axes.pcolormesh(self._ratio, self._energy, self._pdf, **kwargs)
        setup_axes(axes, logy=True)
        plt.colorbar(mesh, ax=axes, label=self.zlabel)

    @cached_property
    def _cdf(self) -> np.ndarray:
        """Conditional cumulative distribution of the migration ratio.
        """
        cdf = cumulative_trapezoid(self._pdf, self._ratio, axis=1, initial=0.)
        if np.any(cdf[:, -1] <= 0.):
            raise ValueError("Cannot normalize a zero-integral PDF")
        return cdf / cdf[:, -1, None]

    @cached_property
    def _ppf(self) -> RectBivariateSpline:
        """Conditional migration PPF in Gaussian quantile coordinates.
        """
        z = np.linspace(-7., 7., 1001)
        u = ndtr(z)
        ratio = np.empty((len(self._energy), len(u)))
        for i, cdf in enumerate(self._cdf):
            ratio[i] = np.interp(u, cdf, self._ratio)
        return RectBivariateSpline(np.log(self._energy), z, ratio, kx=1, ky=1)

    def smear(self, E: ArrayLike, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample measured photon energies.
        """
        if rng is None:
            rng = np.random.default_rng()
        E = np.asarray(E, dtype=float)
        z = rng.standard_normal(E.shape)
        return E * self._ppf.ev(np.log(E), z)
