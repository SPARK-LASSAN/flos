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

"""Unit tests for models.py module.
"""

import inspect

import numpy as np
import pytest
from aptapy.plotting import plt, setup_gca

from flos.models import power_law, time_dependent, BetaprimePulse


def test_parameter():
    """Test the parameter wrapping.
    """
    # Test with a constant parameter.
    constant = 5.0
    norm = time_dependent(constant)
    assert norm() == constant
    assert norm(10) == constant

    # Test with a time-dependent parameter.
    def line(t):
        return 2.0 * t + 1.0

    norm = time_dependent(line)
    assert norm(0) == 1.0
    assert norm(5) == 11.0
    # Make sure we raise an error if we call a time-dependent parameter without a time.
    with pytest.raises(ValueError):
        norm()


def test_power_law():
    """Test the power law model.
    """
    E = 10.0
    t = 5.0

    # Test with constant parameters.
    norm = 1.0
    index = 2.0
    model = power_law(norm, index)
    assert model(E) == norm * E**-index

    # Test with time-dependent parameters.
    def norm(t):
        return 1.0 + 0.1 * t

    def index(t):
        return 2.0 + 0.05 * t

    model = power_law(norm, index)
    assert model(E, t) == norm(t) * E**-index(t)


@pytest.mark.parametrize("decay_index,rise_index", [(2., 2.), (3., 3.), (10., 10.)])
def test_betaprime_pulse(decay_index, rise_index):
    """Test the pulse model.
    """
    plt.figure(inspect.currentframe().f_code.co_name)
    t = np.linspace(0., 200., 500)
    #pulse = betaprime_pulse(amplitude=1.0, onset_time=10.0, peak_time=30.0,
    #                        rise_index=rise_index, decay_index=decay_index)
    pulse = BetaprimePulse(peak_amplitude=1.0, onset_time=10.0, peak_time=30.0,
                           rise_index=rise_index, decay_index=decay_index)
    plt.plot(t, pulse(t), label=f"Decay index={decay_index}, rise index={rise_index}")
    setup_gca(xlabel="Time [s]", legend=True)
