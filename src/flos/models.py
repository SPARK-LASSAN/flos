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

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, wraps
from typing import Callable, Sequence

import numpy as np
from scipy.special import betainc, betaln

from .modeling import AbstractPulse, AbstractSpectralModel, SpectralParameter
from .modeling import spectral_model, time_dependent


@dataclass(frozen=True, kw_only=True)
class BetaprimePulse(AbstractPulse):

    """Asymmetric pulse with power-law rise and decay.
    """

    decay_index: float
    rise_index: float = 2.

    def __post_init__(self):
        """Validate the pulse parameters.
        """
        super().__post_init__()
        if self.rise_index <= 0.:
            raise ValueError("Rise index must be positive")
        if self.decay_index <= 1.:
            raise ValueError("Decay index must exceed one for finite fluence")

    def __call__(self, t):
        """Actual function implementation.
        """
        r, d = self.rise_index, self.decay_index
        u = np.maximum((np.asarray(t) - self.onset_time) / self.rise_time, 0.)
        return self.peak_amplitude * u**r * ((r + d) / (d + r * u))**(r + d)

    @cached_property
    def fluence(self) -> float:
        """Total fluence integrated over the entire pulse.
        """
        r, d = self.rise_index, self.decay_index
        log_norm = ((r + d) * np.log1p(r / d) + (r + 1.) * np.log(d / r) + betaln(r + 1., d - 1.))
        return self.peak_amplitude * self.rise_time * np.exp(log_norm)

    def _cdf(self, t):
        """Cumulative distribution function of the pulse.
        """
        if np.isposinf(t):
            return 1.
        r, d = self.rise_index, self.decay_index
        a, b = r + 1., d - 1.
        u = np.maximum((t - self.onset_time) / self.rise_time, 0.)
        x = r * u / (d + r * u)
        return betainc(a, b, x)

    def integral(self, tmin: float, tmax: float) -> float:
        """Compute the pulse integral using the incomplete beta function.
        """
        return self.fluence * (self._cdf(tmax) - self._cdf(tmin))



@spectral_model
class PowerLaw(AbstractSpectralModel):

    """Simple power-law spectrum.
    """

    normalization: SpectralParameter
    index: SpectralParameter

    def __call__(self, E, t=None):
        """Return the differential photon flux.
        """
        return self._normalization(t) * np.power(E, -self._index(t))



@spectral_model
class CutoffPowerLaw(PowerLaw):

    """Power-law spectrum with an exponential cutoff.
    """

    cutoff_energy: SpectralParameter

    def __call__(self, E, t=None):
        """Return the differential photon flux.
        """
        return super().__call__(E, t) * np.exp(-E / self._cutoff_energy(t))
