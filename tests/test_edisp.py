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

"""Unit tests for edisp.py module.
"""

import numpy as np
import pytest
from aptapy.hist import Histogram1d
from aptapy.plotting import plt, setup_gca

from flos.edisp import EnergyDispersion


# Define a fixture for the Gaussian energy dispersion to be used in multiple tests.
@pytest.fixture(scope="module")
def gaussian_edisp():
    return EnergyDispersion.from_gaussian()


def test_gaussian_edisp(gaussian_edisp):
    """Test the Gaussian energy dispersion.
    """
    edisp = gaussian_edisp

    plt.figure("Energy Dispersion")
    edisp.plot()

    plt.figure("Energy Dispersion Slice")
    r = np.linspace(0.75, 1.25, 1000)
    for E in [100., 1000., 10000.]:
        plt.plot(r, edisp(E, r), label=f"{E:.0f} keV")
    setup_gca(xlabel=edisp.xlabel, ylabel=edisp.zlabel)
    plt.legend()

    plt.figure("Energy Dispersion Random Variates")
    E0 = 1000.
    true_energy = np.full(100000, E0)
    measured_energy = edisp.smear(true_energy)
    h = Histogram1d(xedges=np.linspace(0.75 * E0, 1.25 * E0, 100)).fill(measured_energy)
    h.plot()
