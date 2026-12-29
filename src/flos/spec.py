# Copyright (C) 2026 the LASSAN team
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

from collections.abc import Callable
from enum import Enum

import matplotlib
import numpy as np
from aptapy.plotting import AbstractPlottable, plt, setup_axes
from matplotlib.colors import LogNorm
from scipy.interpolate import RectBivariateSpline

from .typing import ArrayLike



class FluxInterpolation(Enum):

    """Enum class for the flux interpolation methods.
    """

    LIN = "lin"
    LOG = "log"
    LOG1P = "log1p"

    def forward(self, flux, scale=1.):
        """Transform the physical flux into interpolation coordinates.
        """
        match self:
            case FluxInterpolation.LIN:
                return flux
            case FluxInterpolation.LOG:
                return np.log(flux)
            case FluxInterpolation.LOG1P:
                return np.log1p(flux / scale)

    def inverse(self, value, scale=1.):
        """Recover the physical flux from interpolation coordinates.
        """
        match self:
            case FluxInterpolation.LIN:
                return value
            case FluxInterpolation.LOG:
                return np.exp(value)
            case FluxInterpolation.LOG1P:
                return scale * np.expm1(value)



class SourceSpectrum(AbstractPlottable):

    """Class describing a time-dependent source spectrum.
    """

    xlabel = "Time [s]"
    ylabel = "Energy [keV]"
    zlabel = r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]"

    def __init__(self, energies: ArrayLike, times: ArrayLike, flux: ArrayLike | Callable,
                 interpolation: FluxInterpolation = FluxInterpolation.LOG,
                 kx: int = 1, ky: int = 1) -> None:
        """Constructor.

        Arguments
        ---------
        energies : array-like
            The array of energy values (in keV), of shape (Ne,).

        times : array-like
            The array of time values (in s), of shape (Nt,).

        flux : array-like or callable
            The differential photon flux (in cm^-2 s^-1 keV^-1) at each point.
            This can be either an array of shape (Ne, Nt) or a callable that takes
            two arguments (energy and time) and returns the appropriate array of
            flux values.

        interpolation : FluxInterpolation, optional
            The interpolation method to use for the flux. Options are: linear
            (FluxInterpolation.LIN), logarithmic (FluxInterpolation.LOG) and
            log1p (FluxInterpolation.LOG1P).

        kx : int, optional
            The degree of the spline in the energy dimension. Default is 1 (linear).

        ky : int, optional
            The degree of the spline in the time dimension. Default is 1 (linear).
        """
        self._energies = np.asarray(energies)
        self._times = np.asarray(times)
        # If the flux is provided as a callable, evaluate it on the grid defined
        # by energies and times.
        if callable(flux):
            self._flux = flux(self._energies[:, None], self._times[None, :])
        else:
            self._flux = np.asarray(flux)
        # Check that the dimensions match.
        if self._flux.shape != (len(self._energies), len(self._times)):
            raise ValueError("Flux shape does not match energy and time edges")
        self._interpolation = interpolation
        self._flux_scale = 1.e-12 * np.max(self._flux) or 1.
        # Build the actual spline. Note we are doing a linear interpolation in
        # time and a logarithmic interpolation in energy and flux.
        x = np.log(self._energies)
        y = self._times
        z = self._interpolation.forward(self._flux, scale=self._flux_scale)
        # Note we favor composition over inheritance here, since we are not
        # reimplementing all the general machinery for integrals and derivatives
        # of bivariate splines.
        self._flux_spline = RectBivariateSpline(x, y, z, kx=1, ky=1)

    def __call__(self, E: ArrayLike, t: ArrayLike, grid: bool = False) -> np.ndarray:
        """Overloaded method.

        Arguments
        ---------
        E : array-like
            The energy values (in keV) at which to evaluate the spectrum.

        t : array-like
            The time values (in s) at which to evaluate the spectrum.

        grid : bool, optional
            If True, the output will be a 2D array with shape (len(E), len(t)),
            representing the flux at each combination of energy and time.

        Returns
        -------
        flux : ndarray
            The interpolated flux values (in cm^-2 s^-1 keV^-1) at the specified
            energies and times.
        """
        val = self._flux_spline(np.log(E), t, grid=grid)
        return self._interpolation.inverse(val, scale=self._flux_scale)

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
        kwargs.setdefault("norm", LogNorm())
        mesh = axes.pcolormesh(self._times, self._energies, self._flux, **kwargs)
        setup_axes(axes, logy=True)
        plt.colorbar(mesh, ax=axes, label=self.zlabel)
