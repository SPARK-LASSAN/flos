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

import inspect

import numpy as np
import pytest
from aptapy.hist import Histogram1d
from aptapy.plotting import plt, setup_gca
from scipy.stats import norm

from flos.edisp import EnergyDispersion


@pytest.fixture(scope="module")
def gaussian_edisp():
    return EnergyDispersion.from_gaussian()


@pytest.fixture
def uniform_edisp(scope="function"):
    return EnergyDispersion([10., 100.], [0., .1, .6, 1.],
                            [[0.5, 0.5, 0.5, 0.5], [1., 1., 1., 1.]])


@pytest.mark.parametrize("bad", [
    [], [1], [[1, 2]], [0, 1], [-1, 1], [1, 1], [2, 1], [1, np.nan], [1, np.inf],
    ])
def test_invalid_energy_nodes(bad):
    """Test that invalid energy nodes raise a ValueError.
    """
    with pytest.raises(ValueError, match="(?i)energ"):
        EnergyDispersion(bad, [0, 1, 2], np.ones((2, 3)))


@pytest.mark.parametrize("bad", [
    [], [0, 1], [[0, 1, 2]], [-1, 0, 1], [0, 1, 1], [0, 2, 1], [0, 1, np.nan], [0, 1, np.inf],
])
def test_invalid_ratio_nodes(bad):
    """Test that invalid ratio nodes raise a ValueError.
    """
    with pytest.raises(ValueError, match="(?i)migration"):
        EnergyDispersion([1, 2], bad, np.ones((2, 3)))


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 3, 1), (2, 4), (1, 3)])
def test_invalid_pdf_shape(shape):
    """Test that invalid pdf shapes raise a ValueError.
    """
    with pytest.raises(ValueError, match="dimensions"):
        EnergyDispersion([1, 2], [0, 1, 2], np.ones(shape))


@pytest.mark.parametrize("bad", [-.01, np.nan, np.inf, -np.inf])
def test_invalid_pdf_values(bad):
    """Test that invalid pdf values raise a ValueError.
    """
    with pytest.raises(ValueError, match="density"):
        EnergyDispersion([1, 2], [0, 1, 2], [[1, 2, bad], [1, 2, 3]])


def test_empty_cdf_row():
    """Test that an empty row in the pdf raises a ValueError when computing the cdf.
    """
    response = EnergyDispersion([1, 2], [0, 1, 2], [[1, 2, 1], [0, 0, 0]])
    with pytest.raises(ValueError, match="zero-integral"):
        response._cdf_matrix


def test_pdf_interpolation():
    """Test that the pdf interpolation works as expected for a dummy model.
    """
    # Define the model.
    def model(E, r):
        return E**-.3 * np.exp(-3 * (r - .7)**2)

    # Build the energy dispersion object.
    E = np.array([10., 50., 1000.])
    r = np.array([0., .3, .7, 1., 1.8])
    edisp = EnergyDispersion(E, r, model(E[:, None], r))
    # Test the interpolation at some points.
    x = np.array([10., 32., 75., 1000.])
    y = np.array([0., .4, .9, 1.8])
    # Scalar...
    assert edisp(32., .4) == pytest.approx(model(32., .4))
    # Pairwise...
    assert np.allclose(edisp(x, y), model(x, y))
    # Broadcasting...
    assert np.allclose(edisp(x[:, None], y), model(x[:, None], y))


def test_uniform_cdf(uniform_edisp):
    """Test that the uniform energy dispersion has the expected cdf.

    For a uniform pdf, the cdf (after normalization) is basically reproducing the
    ratio nodes for all the rows.
    """
    assert np.allclose(uniform_edisp._cdf_matrix, [[0, .1, .6, 1.]] * 2)


def test_triangular_cdf():
    """Simple test with a triangular pdf to check that the cdf is computed correctly.

    This is a two-row pdf with a triangular shape, one ascending and the other descending.
    The cdf should be quadratic in both cases. Note the first row is normalized, while
    the second is not.
    """
    r = np.array([0., .2, .5, .8, 1.])
    edisp = EnergyDispersion([1., 2.], r, [2 * r, 9 * (1-r)])
    assert np.allclose(edisp._cdf_matrix, [r**2., 1 - (1-r)**2.])


def test_gaussian_cdf(gaussian_edisp):
    """Test that the cdf of the gaussian has the expected properties.
    """
    cdf = gaussian_edisp._cdf_matrix
    # The cdf should be finite, start at 0 and end at 1 for all rows.
    assert np.isfinite(cdf).all()
    assert np.all(cdf[:, 0] == 0.)
    assert np.all(cdf[:, -1] == 1.)
    # The cdf should be monotonically increasing for all rows.
    assert np.all(np.diff(cdf, axis=1) >= 0)
    # Check on the quantiles.
    q = gaussian_edisp._ppf(np.log(np.geomspace(30, 300000, 37)), np.linspace(-7, 7, 2001))
    assert np.all((q >= 0) & (q <= 2))
    assert np.all(np.diff(q, axis=1) >= -1e-14)


@pytest.mark.parametrize("stochastic,constant", [(.03, .01), (.03, .02), (.05, .03),])
def test_gaussian_resolution(stochastic, constant):
    """Test the gaussian parametrization of the energy dispersion.
    """
    kwargs = dict(pivot_energy=662., stochastic=stochastic, constant=constant)
    assert EnergyDispersion.default_resolution(662., **kwargs) > stochastic
    energy = np.geomspace(30., 300000., 37)
    res = EnergyDispersion.default_resolution(energy, **kwargs)
    plt.figure(inspect.currentframe().f_code.co_name)
    plt.plot(energy, res, label=f"Stochastic={stochastic}, constant={constant}")
    setup_gca(xlabel="Energy [keV]", ylabel=r"$\sigma_E / E$", logx=True, legend=True)


def test_gaussian_plot(gaussian_edisp):
    """Test the plotting of the gaussian energy dispersion.
    """
    plt.figure(inspect.currentframe().f_code.co_name)
    gaussian_edisp.plot()


@pytest.mark.parametrize("energy", (100., 1000., 10000.))
def test_gaussian_slices(gaussian_edisp, energy):
    """Test the slicing of the gaussian energy dispersion.
    """
    plt.figure(inspect.currentframe().f_code.co_name)
    r = np.linspace(0.75, 1.25, 1000)
    pdf = gaussian_edisp(energy, r)
    sigma = EnergyDispersion.default_resolution(energy)
    expected = norm.pdf(r, loc=1., scale=sigma)
    max_error = np.max(np.abs(pdf - expected) / expected)
    # Note we get a few permille error in the tails due to the interpolation of
    # the pdf, which is to be expected.
    assert max_error < 1e-2, f"Max error {max_error:.2e} exceeds tolerance"
    plt.plot(r, pdf, label=f"{energy:.0f} keV")
    setup_gca(xlabel=gaussian_edisp.xlabel, ylabel=gaussian_edisp.zlabel, legend=True)


@pytest.mark.parametrize("energy", (100., 1000., 10000.))
def test_gaussian_smearing(gaussian_edisp, energy):
    """Test the Gaussian energy dispersion.
    """
    plt.figure(f"{inspect.currentframe().f_code.co_name}_{energy:.0f}keV")
    n = 100000
    true_energy = np.full(n, energy)
    measured_energy = gaussian_edisp.smear(true_energy)
    sigma = EnergyDispersion.default_resolution(energy)
    bin_edges = np.linspace(energy - 5. * sigma * energy, energy + 5. * sigma * energy, 101)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    bin_width = bin_edges[1] - bin_edges[0]
    expected = norm.pdf(bin_centers / energy, loc=1., scale=sigma)
    h = Histogram1d(xedges=bin_edges).fill(measured_energy)
    h.plot()
    plt.plot(bin_centers, n * bin_width / energy * expected)
    setup_gca(xlabel="Energy [keV]")