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


import matplotlib
import numpy as np
from aptapy.plotting import plt, setup_gca
from loguru import logger
from matplotlib.colors import LogNorm
from scipy.interpolate import RectBivariateSpline



class SourceSpectrum(RectBivariateSpline):

    """Class describing a time-dependent source spectrum.
    """

    ENERGY_LABEL = "Energy [keV]"
    TIME_LABEL = "Time [s]"
    FLUX_LABEL = r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]"

    def __init__(self, energies, times, flux) -> None:
        """Constructor.

        Arguments
        ---------
        energies : array-like
            The array of energy values (in keV), of shape (Ne,).

        times : array-like
            The array of time values (in s), of shape (Nt,).

        flux : array-like
            The differential photon flux (in cm^-2 s^-1 keV^-1) at each point,
            of shape (Ne, Nt).
        """
        self._energies = np.asarray(energies)
        self._times = np.asarray(times)
        self._flux = np.asarray(flux)
        # Check that the dimensions match.
        if self._flux.shape != (len(self._energies), len(self._times)):
            raise ValueError("Flux shape does not match energy and time edges")
        # Build the actual spline. Note we are doing a linear interpolation in
        # time and a logarithmic interpolation in energy and flux.
        super().__init__(np.log(self._energies), self._times, np.log(self._flux), kx=1, ky=1)

    def __call__(self, E, t, grid=False):
        """Overloaded method.
        """
        return np.exp(super().__call__(np.log(E), t, grid=grid))

    def plot_input_data(self, axes: matplotlib.axes.Axes = None, **kwargs):
        """Plot the input data.
        """
        if axes is None:
            axes = plt.gca()
        kwargs.setdefault("shading", "nearest")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm())
        mesh = axes.pcolormesh(self._times, self._energies, self._flux, **kwargs)
        setup_gca(xlabel=self.TIME_LABEL, ylabel=self.ENERGY_LABEL, logy=True,
                  xmin=self._times.min(), xmax=self._times.max(),
                  ymin=self._energies.min(), ymax=self._energies.max())
        plt.colorbar(mesh, ax=axes, label=self.FLUX_LABEL)

    def plot(self, axes: matplotlib.axes.Axes = None, grid_size: int = 200, **kwargs):
        """Plot the spectrum.
        """
        if axes is None:
            axes = plt.gca()
        kwargs.setdefault("shading", "gouraud")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm())
        t = np.linspace(self._times.min(), self._times.max(), grid_size)
        E = np.geomspace(self._energies.min(), self._energies.max(), grid_size)
        mesh = axes.pcolormesh(t, E, self(E, t, grid=True), **kwargs)
        setup_gca(xlabel=self.TIME_LABEL, ylabel=self.ENERGY_LABEL, logy=True)
        plt.colorbar(mesh, ax=axes, label=self.FLUX_LABEL)

