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

"""Simple example for the simulation of a single-pulse solar flare.
"""

import numpy as np
from aptapy.plotting import plt, setup_gca

from flos.aeff import EffectiveArea
from flos.edisp import EnergyDispersion
from flos.irf import IRF
from flos.models import betaprime_pulse, power_law
from flos.spec import CountSpectrum, SourceSpectrum
from flos import tasks


norm = betaprime_pulse(amplitude=10., onset_time=10., peak_time=30., decay_index=5.)
index = 2.
time_grid = np.linspace(0., 250., 500)

model = power_law(norm, index)


def simulate():
    """Run a simulation.
    """
    tasks.simulate(model, time_grid)


def plot_pulse_profile():
    """Plot the pulse profile.
    """
    t = np.linspace(0., 250., 500)
    plt.figure("Pulse profile")
    plt.plot(t, norm(t))
    setup_gca(xlabel="Time [s]", ylabel="Rate [a.u.]")
    plt.show()



if __name__ == "__main__":
    #plot_pulse_profile()
    simulate()