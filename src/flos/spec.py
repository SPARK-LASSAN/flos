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
        super().__init__(*self.load_dir(data_dir))

    @staticmethod
    def load_file(file_path: pathlib.Path):
        """Load a single file in the legacy data format, i.e., a csv file
        containing a spectrum for a given time interval.

        The basic format is as follows:

        Bin start (keV),Bin end (keV),Flux (photons/s/cm2/keV)
        3.00000,3.33300,3.32209e+06
        ...

        and the time interval is encoded in the file name, e.g.,
        hxr_spec_20020723_003400-003420.csv
        """
        logger.debug(f"Reading {file_path}...")
        file_name = file_path.name
        time_string = file_name.split("_")[-1].split(".")[0]
        tmin, tmax = (int(t) for t in time_string.split("-"))
        emin, emax, flux = np.loadtxt(file_path, delimiter=",", skiprows=1, unpack=True)
        energy_edges = np.append(emin, emax[-1])
        return energy_edges, (tmin, tmax), flux

    @staticmethod
    def load_dir(data_dir: pathlib.Path):
        """Load data in the legacy data format.

        We have a long way to go, here, in order to define a sensible format for
        flare data. As a first attempt, Melissa handed me a bunch of csv files,
        each containing a spectrum for a given time interval.

        ```
        Bin start (keV),Bin end (keV),Flux (photons/s/cm2/keV)
        3.00000,3.33300,3.32209e+06
        ...
        ```


        Needless to say, this is fragile, and we will need to come up with something
        more robust.
        """
        energy_edges = None
        time_edges = []
        flux = []

        # Loop over the input files.
        logger.info(f"Loading spectral data from {data_dir}...")
        for file_path in sorted(data_dir.glob("*.csv")):
            _energy_edges, (tmin, tmax), _flux = LegacySpectrum.load_file(file_path)
            if energy_edges is None:
                energy_edges = _energy_edges
            elif not np.allclose(energy_edges, _energy_edges):
                raise ValueError(f"Energy edges in {file_path} do not match previous files")
            if len(time_edges) == 0:
                time_edges.append(tmin)
            #else:
            #    if not np.isclose(time_edges[-1], tmin):
            #        raise ValueError(f"Time edges in {file_path} do not match previous files")
            time_edges.append(tmax)
            flux.append(_flux)
        time_edges = np.asarray(time_edges)
        flux = np.asarray(flux)
        return energy_edges, time_edges, flux.T

    def plot_time_slice(self, time_index: int = 0):
        """
        """
        E = np.sqrt(self._energy_edges[:-1] * self._energy_edges[1:])
        F = self._flux.T[time_index]
        plt.plot(E, F)
        setup_gca(xlabel="Energy [keV]", ylabel="Flux", logx=True, logy=True)



if __name__ == "__main__":
    spec = LegacySpectrum(SPEC_DATA_DIR / "20020723")