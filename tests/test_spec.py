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
from aptapy.hist import Histogram1d
from aptapy.plotting import plt, setup_gca

from flos.aeff import EffectiveArea
from flos.models import power_law, power_law_integral
from flos.spec import CountSpectrum, SourceSpectrum


@dataclass(frozen=True)
class Params:
    """A simple data class for the toy setup, to be used as the unique source
    of truth for the toy model.
    """
    emin: float = 100.
    emax: float = 10000.
    duration: float = 100.
    index: float = 1.

def norm(t):
    """Time-dependent normalization for the toy model.
    """
    return 0.05 * (1. - 0.9 * t  / Params.duration)


# The glorious toy model.
toy_model = power_law(norm, Params.index)



def test_toy_model(grid_size: int = 50):
    """Basic tests using the toy model.
    """
    base_name = inspect.currentframe().f_code.co_name

    # Define the energy and time edges and build the flux array.
    energies = np.geomspace(Params.emin, Params.emax, grid_size)
    times = np.linspace(0., Params.duration, grid_size)
    spec = SourceSpectrum(energies, times, toy_model)

    # Plot the interpolated spectrum.
    plt.figure(f"{base_name}_spectrum")
    spec.plot()

    # Plot a slice at a given time with a fine energy grid.
    E = np.geomspace(Params.emin, Params.emax, 500)
    t0 = Params.duration / 3.
    model = toy_model(E, t0)
    interp = spec(E, t0)
    plt.figure(f"{base_name}_slice_at_{t0:.2f}s")
    plt.plot(E, model, label="Original model")
    plt.plot(E, interp, label="Interpolated")
    setup_gca(xlabel=SourceSpectrum.ylabel, ylabel=SourceSpectrum.zlabel,
              logx=True, logy=True)
    ratio = interp / model
    max_error = np.max(np.abs(ratio - 1.))
    plt.text(0.6, 0.9, f"Max error: {max_error:.2e}", transform=plt.gca().transAxes)
    assert max_error < 1e-2, f"Max error {max_error:.2e} exceeds tolerance"

    # Plot a slice at a given energy with a fine time grid.
    E0 = 0.05 * (Params.emin + Params.emax)
    t = np.linspace(0., Params.duration, 500)
    model = toy_model(E0, t)
    interp = spec(E0, t)
    plt.figure(f"{base_name}_slice_at_{E0:.2f}keV")
    plt.plot(t, model, label="Original model")
    plt.plot(t, interp, label="Interpolated")
    setup_gca(xlabel=SourceSpectrum.xlabel, ylabel=SourceSpectrum.zlabel)
    ratio = interp / model
    max_error = np.max(np.abs(ratio - 1.))
    plt.text(0.6, 0.9, f"Max error: {max_error:.2e}", transform=plt.gca().transAxes)
    assert max_error < 1e-2, f"Max error {max_error:.2e} exceeds tolerance"

    # Plot the light curve integrated over the full energy range.
    plt.figure(f"{base_name}_light_curve")
    spec.light_curve.plot()

    expected = power_law_integral(norm(times), Params.index, Params.emin, Params.emax)
    ratio = spec.light_curve(times) / expected
    max_error = np.max(np.abs(ratio - 1.))
    plt.text(0.6, 0.9, f"Max error: {max_error:.2e}", transform=plt.gca().transAxes)
    assert max_error < 1e-2, f"Max error {max_error:.2e} exceeds tolerance"
    setup_gca(xlabel=SourceSpectrum.xlabel, ylabel="Integrated flux [cm$^{-2}$ s$^{-1}$]")


def test_toy_counts(grid_size: int = 50):
    """Basic tests using the toy model to compute counts.
    """
    base_name = inspect.currentframe().f_code.co_name

    # Define the energy and time edges and build the flux array.
    energies = np.geomspace(Params.emin, Params.emax, grid_size)
    times = np.linspace(0., Params.duration, grid_size)
    spec = SourceSpectrum(energies, times, toy_model)
    aeff = EffectiveArea()
    counts = CountSpectrum.from_source(spec, aeff)

    # Plot the counts as a function of time.
    plt.figure(f"{base_name}_counts")
    counts.plot()

    # Light curve integrated over the full energy range.
    plt.figure(f"{base_name}_light_curve")
    counts.light_curve.plot()

    # Random variates from the count spectrum.
    t, E = counts.sample()
    plt.figure(f"{base_name}_random_times")
    h1 = Histogram1d(xedges=np.linspace(0., Params.duration, 50)).fill(t)
    h1.plot()
    plt.figure(f"{base_name}_random_energies")
    h2 = Histogram1d(xedges=np.geomspace(Params.emin, Params.emax, 50)).fill(E)
    setup_gca(logx=True, xlabel=CountSpectrum.ylabel, ylabel="Counts")
    h2.plot()