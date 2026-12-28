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


import pathlib
from importlib.resources import files

import matplotlib
import numpy as np
from aptapy.plotting import plt, setup_gca
from loguru import logger
from matplotlib.colors import LogNorm
from scipy.interpolate import RectBivariateSpline, PchipInterpolator



from flos import __name__ as __package_name__


SPEC_DATA_DIR = files(__package_name__) / "data" / "spectra"



class Spectrum(RectBivariateSpline):

    """Class describing a time-dependent spectrum.
    """

    def __init__(self, energy_edges, time_edges, flux) -> None:
        """Constructor.

        Arguments
        ---------
        energy_edges : array-like
            The edges of the energy bins.

        time_edges : array-like
            The edges of the time bins.

        flux : array-like
            The differential photon flux averaged over each bin.
        """
        self._energy_edges = np.asarray(energy_edges)
        self._time_edges = np.asarray(time_edges)
        self._flux = np.asarray(flux)

        # Check that the dimensions match.
        if self._flux.shape != (len(self._energy_edges) - 1, len(self._time_edges) - 1):
            raise ValueError("Flux shape does not match energy and time edges")
        # Check that the time bins are sorted in ascending order.
        dt = np.diff(self._time_edges)
        if not np.all(dt > 0):
            raise ValueError("Time bins are not sorted in ascending order")

        # Build the actual spline. Note we are doing a linear interpolation in
        # time and a logarithmic interpolation in energy and flux.
        E = np.sqrt(self._energy_edges[:-1] * self._energy_edges[1:])
        t = 0.5 * (self._time_edges[:-1] + self._time_edges[1:])
        super().__init__(np.log(E), t, np.log(self._flux), kx=1, ky=1)

    def __call__(self, E, t, grid=False):
        """Overloaded method.
        """
        return np.exp(super().__call__(np.log(E), t, grid=grid))

    def plot_input_data(self, axes: matplotlib.axes.Axes = None, **kwargs):
        """Plot the input data.
        """
        if axes is None:
            axes = plt.gca()
        kwargs.setdefault("shading", "flat")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm())
        mesh = axes.pcolormesh(self._time_edges, self._energy_edges, self._flux, **kwargs)
        setup_gca(xlabel="Time [s]", ylabel="Energy [keV]", logy=True)
        plt.colorbar(mesh, ax=axes, label=r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")

    def plot(self, axes: matplotlib.axes.Axes = None, grid_size: int = 100, **kwargs):
        """Plot the spectrum.
        """
        if axes is None:
            axes = plt.gca()
        kwargs.setdefault("shading", "auto")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm())
        t = np.linspace(self._time_edges.min(), self._time_edges.max(), grid_size)
        E = np.geomspace(self._energy_edges.min(), self._energy_edges.max(), grid_size)
        mesh = axes.pcolormesh(t, E, self(E, t, grid=True), **kwargs)
        setup_gca(xlabel="Time [s]", ylabel="Energy [keV]", logy=True)
        plt.colorbar(mesh, ax=axes, label=r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")



class LegacySpectrum(Spectrum):

    """Class describing a time-dependent spectrum expressed in the legacy
    data format.
    """

    def __init__(self, data_dir: pathlib.Path) -> None:
        """Initialize the spectrum.
        """
        super().__init__(*self.load_legacy_data(data_dir))

    @staticmethod
    def load_legacy_data(data_dir: pathlib.Path):
        """Load data in the legacy data format.

        We have a long way to go, here, in order to define a sensible format for
        flare data. As a first attempt, Melissa handed me a bunch of csv files,
        each containing a spectrum for a given time interval.

        ```
        Bin start (keV),Bin end (keV),Flux (photons/s/cm2/keV)
        3.00000,3.33300,3.32209e+06
        ...
        ```

        The time interval is encoded in the file name, e.g., hxr_spec_20020723_003400-003420.csv

        Needless to say, this is fragile, and we will need to come up with something
        more robust.
        """
        energy_edges = []
        time_edges = []
        flux = []

        # Loop over the input files.
        logger.info(f"Loading spectral data from {data_dir}...")
        for file_path in sorted(data_dir.glob("*.csv")):
            logger.debug(f"Reading {file_path}...")
            file_name = file_path.name
            time_interval = file_name.split("_")[-1].split(".")[0]
            tmin, tmax = (int(t) for t in time_interval.split("-"))
            emin, emax, F = np.loadtxt(file_path, delimiter=",", skiprows=1, unpack=True)
            if len(time_edges) == 0:
                time_edges.append(tmin)
                energy_edges = np.append(emin, emax[-1])
            time_edges.append(tmax)
            flux.append(F)
        time_edges = np.asarray(time_edges)
        flux = np.asarray(flux)
        return energy_edges, time_edges, flux.T


if __name__ == "__main__":
    spec = LegacySpectrum(SPEC_DATA_DIR / "20020723")