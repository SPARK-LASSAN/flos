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
from aptapy.plotting import AbstractPlottable
from scipy.interpolate import InterpolatedUnivariateSpline


class EffectiveArea(InterpolatedUnivariateSpline, AbstractPlottable):

    """Small class describing an effective area table.

    For the time being we keep this simple and load the thing from a simple
    two-column text file. For an instrument spanning four decades of energy,
    I think we want to put some thought into whether we want to stick to the
    OGIP standard or do something different.
    """

    label: str = "Effective Area"
    xlabel: str = "Energy [keV]"
    ylabel: str = "Effective Area [cm$^2$]"

    # I am putting the initial effective area table here as a string, so that we
    # don't start polluting the repo with random files before we have a clear
    # idea about how we would like to store the thing.
    _AEFF_TABLE = """Energy (MeV)	Effective Area (cm^2)
    0.010   10.
    0.030	1127.00
    0.100	1783.38
    0.300	1857.14
    0.700	1696.46
    1.000	1611.36
    3.000	1462.33
    10.000	1505.02
    13.000	1512.40
    20.000	1511.03
    40.000	1376.51
    100.000	1045.66
    300.000	598.72
    1000.000 10.
    """

    def __init__(self, k: int = 1) -> None:
        """Initialize the effective area table.

        Arguments
        ---------
        k : int
            The degree of the spline. Default is 3 (cubic spline).
        """
        self._x, self._y = np.loadtxt(self._AEFF_TABLE.splitlines(), skiprows=1, unpack=True)
        self._x *= 1000. # Convert from MeV to keV.
        super().__init__(self._x, self._y, k=k)

    def energy_grid(self, n: int = 100) -> np.ndarray:
        """Return a logarithmically spaced energy grid.

        Arguments
        ---------
        n : int
            The number of points in the grid. Default is 100.

        Returns
        -------
        np.ndarray
            The logarithmically spaced energy grid.
        """
        return np.geomspace(self._x.min(), self._x.max(), n)

    def _render(self, axes: matplotlib.axes.Axes, **kwargs) -> None:
        """Overloaded method necessary for the AbstractPlottable aptapy interface.

        Arguments
        ---------
        axes : matplotlib.axes.Axes
            The axes to plot on.

        kwargs : keyword arguments
            Additional keyword arguments.
        """
        x = self.energy_grid()
        y = self(x)
        axes.plot(x, y, **kwargs)
        axes.plot(self._x, self._y, "o")
        axes.set_xscale("log")
