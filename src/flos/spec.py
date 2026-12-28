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





class Spectrum2:

    """Class describing a time-dependent spectrum.

    We have a long way to go, here, in order to define a sensible format for
    flare data. As a first attempt, Melissa handed me a bunch of csv files,
    each containing a spectrum for a given time interval.

    ```
    Bin start (keV),Bin end (keV),Flux (photons/s/cm2/keV)
    3.00000,3.33300,3.32209e+06
    ...
    ```

    The time interval is encode in the file name, e.g., hxr_spec_20020723_003400-003420.csv

    Needless to say, this is fragile, and we will need to come up with something
    more robust.
    """

    def __init__(self, data_dir: pathlib.Path) -> None:
        """Initialize the spectrum.
        """
        self._emin = None
        self._emax = None
        self._time_edges = []
        self._time = []
        self._flux = []

        # Loop over the input files.
        logger.info(f"Loading spectral data from {data_dir}...")
        for file_path in sorted(data_dir.glob("*.csv")):
            logger.debug(f"Reading {file_path}...")
            file_name = file_path.name
            time_interval = file_name.split("_")[-1].split(".")[0]
            tmin, tmax = (int(t) for t in time_interval.split("-"))
            self._time.append((tmin + tmax) / 2.)
            emin, emax, flux = np.loadtxt(file_path, delimiter=",", skiprows=1, unpack=True)
            # Minimal cross check to make sure that the spectra all have the
            # same underlying energy binning.
            if self._emin is None:
                self._emin = emin
                self._emax = emax
                self._time_edges.append(tmin)
            else:
                if not np.allclose(self._emin, emin) or not np.allclose(self._emax, emax):
                    raise RuntimeError(f"Energy bins do not match in {file_path}")
            self._time_edges.append(tmax)
            self._flux.append(flux)

        # Note I am doing the geometric mean, here. We can discuss whether this
        # is the right thing to do, and whether we should provide an option.
        self._energy = np.sqrt(self._emin * self._emax)
        self._flux = np.array(self._flux)
        self._time = np.array(self._time)
        self._time_edges = np.array(self._time_edges)
        # Make sure the times are sorted.
        if not np.all(np.diff(self._time) >= 0):
            raise RuntimeError("Time bins are not sorted in ascending order")

        # Monothonic interpolation of the cumulative flux in time.
        dt = np.diff(self._time_edges)
        # Integrated fluence in each time interval.
        fluence = self._flux * dt[:, None]
        # Cumulative fluence at the time-bin edges.
        cumulative = np.vstack([
            np.zeros_like(self._flux[0]),
            np.cumsum(fluence, axis=0),
        ])
        self._cumulative = cumulative

        # Interpolate along the time axis.
        spline = PchipInterpolator(
            self._time_edges,
            cumulative,
            axis=0,
            extrapolate=False,
        )

        # Recover the instantaneous differential flux.
        instantaneous = spline.derivative()



        # Initialize the actual spline. Note we are doing a linear interpolation
        # in time and a logarithmic interpolation in flux and energy.
        self._flux_floor = self._flux.max() * 1.e-12
        E = np.log(self._energy)
        F = np.log1p(self._flux / self._flux_floor)
        # Use inheritance or composition?
        self._spline = RectBivariateSpline(self._time, E, F, kx=1, ky=1)

    def __call__(self, time, energy):
        """Evaluate the differential photon flux.
        """
        return np.expm1(self._spline.ev(time, np.log(energy)))

    def spectrum(self, time):
        """Return the spectrum at a given time.
        """
        return self(time, self.energy)

    def light_curve(self, energy):
        """Return the light curve at a given energy.
        """
        return self(self.time, energy)

    def plot(self):
        """Plot the spectrum.
        """
        t = np.linspace(self._time.min(), self._time.max(), 100)
        E = np.geomspace(self._energy.min(), self._energy.max(), 100)
        F = self(t, E)
        ax = plt.gca()
        mesh = ax.pcolormesh(t, E, F.T, shading="auto", norm=LogNorm(),
                     cmap="inferno")
        ax.set_yscale("log")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Energy [keV]")

        fig.colorbar(mesh, ax=ax, label=r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")
