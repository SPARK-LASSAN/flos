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

"""Unit tests for spec.py module.
"""

import inspect
from dataclasses import dataclass

import numpy as np
from aptapy.plotting import plt, setup_axes, residual_axes

from flos.spec import SourceSpectrum


@dataclass(frozen=True)
class ToySetup:
    """A simple data class for the toy setup, to be used as the unique source
    of truth for the toy model.

    Note that, in order to keep the formulae simple, we assume that time is
    starting from zero.
    """

    emin: float = 100.
    emax: float = 10000.
    duration: float = 100.
    index: float = 1.


def toy_model(E, t):
   """Toy spectral model for testing purposes.

   This is basically a power-law in energy with a time-dependent normalization
   and provides the flux in units of cm^-2 s^-1 keV^-1 for a given energy and time.
   Note the flux is identically zero at the end of the pre-defined duration.
   """
   return (1. - 0.9 * t / ToySetup.duration) * (E / ToySetup.emin)**-ToySetup.index


def test_toy_model():
    """Basic tests using the toy model.
    """
    base_name = inspect.currentframe().f_code.co_name

    # Define the energy and time edges and build the flux array.
    energy_grid = np.geomspace(ToySetup.emin, ToySetup.emax, 21)
    time_grid = np.linspace(0., ToySetup.duration, 11)
    flux = toy_model(energy_grid[:, None], time_grid[None, :])
    spec = SourceSpectrum(energy_grid, time_grid, flux)

    # Plot the raw input data.
    plt.figure(f"{base_name}_input_data")
    spec.plot_input_data()

    # Plot the interpolated spectrum.
    plt.figure(f"{base_name}_interpolated")
    spec.plot()

    # Compare the model and the interpolated spectrum at a given time.
    E = np.geomspace(ToySetup.emin, ToySetup.emax, 250)
    for t0 in (0., 23.5, ToySetup.duration - 1., ToySetup.duration):
        model = toy_model(E, t0)
        interp = spec(E, t0)
        fig, ax1, ax2 = residual_axes(num=f"{base_name}_comparison_at_{t0:.1f}s")
        ax1.plot(E, model, label="Toy model")
        ax1.plot(E, interp, label="Interpolated spectrum")
        setup_axes(ax1, ylabel="Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]", logx=True,
                   logy=True, legend=True)
        ratio = interp / model
        print(ratio)
        ax2.plot(E, ratio, label="Ratio", color="black")
        setup_axes(ax2, xlabel="Energy [keV]", ylabel="Ratio", logx=True)

