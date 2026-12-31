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

"""Basic task definitions for the LASSAN fast-simulation framework.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from aptapy.hist import Histogram1d
from aptapy.plotting import plt, setup_gca
from astropy.io import fits

from flos.aeff import EffectiveArea
from flos.edisp import EnergyDispersion
from flos.event import EventList
from flos.irf import IRF
from flos.spec import CountSpectrum, SourceSpectrum


@dataclass(frozen=True)
class SimulationDefaults:

    """Default parameters for the simulation task.
    """

    energy_grid = IRF.ENERGY_GRID



def simulate(model: Callable, time_grid: np.ndarray):
    """Run a simulation.
    """
    aeff = EffectiveArea()
    edisp = EnergyDispersion.from_gaussian()
    spec = SourceSpectrum(SimulationDefaults.energy_grid, time_grid, model)
    count_spectrum = CountSpectrum.from_source(spec, aeff)
    time_, true_energy = count_spectrum.sample()
    measured_energy = edisp.smear(true_energy)
    event_list = EventList.from_arrays(time_, measured_energy, true_energy)
    event_list.write("events.fits", overwrite=True)


def quicklook(file_path: str):
    """Quick-look analysis.
    """
    with fits.open(file_path) as hdu_list:
        event_data = hdu_list[1].data
    t = event_data["TIME"]
    E = event_data["ENERGY"]

    plt.figure("Light curve")
    h1 = Histogram1d(xedges=np.linspace(0., 250., 100), xlabel="Time [s]").fill(t)
    h1.plot()

    plt.figure("Count spectrum")
    h2 = Histogram1d(xedges=np.geomspace(10., 10000., 100), xlabel="Energy [keV]").fill(E)
    setup_gca(logx=True, logy=True)
    h2.plot()

    plt.show()