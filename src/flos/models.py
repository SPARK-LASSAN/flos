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

from .modeling import AbstractPulse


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

    def integral(self, tmin: float, tmax: float, points: Sequence[float] = None) -> float:
        """Compute the pulse integral using the incomplete beta function.
        """
        if points is not None:
            raise ValueError("Points argument is not supported for BetaprimePulse integral")
        return self.fluence * (self._cdf(tmax) - self._cdf(tmin))





def time_dependent(parameter: float | Callable) -> Callable:
    """Promote a scalar or time-dependent spectral parameter to a callable.

    Parameters
    ----------
    parameter : float or callable
        A constant value or a function of time.

    Returns
    -------
    callable
        A function accepting an optional time argument. Constant parameters
        return the same value independently of time.

    Examples
    --------
    >>> norm = time_dependent(2.)
    >>> norm()
    2.0
    >>> norm(100.)
    2.0
    >>> index = time_dependent(lambda t: 1. + 0.1 * t)
    >>> index(10.)
    2.0
    """
    if not callable(parameter):
        return lambda t=None: parameter

    def wrapper(t=None):
        # This is handling the case of a time-dependent parameter with no time argument.
        if t is None:
            raise ValueError("A time-dependent parameter cannot be called without arguments.")
        return parameter(t)

    return wrapper


def spectral_model(model: Callable) -> Callable:
    """Decorate a spectral model factory to support time-dependent parameters.
    """
    @wraps(model)
    def wrapper(*args, **kwargs):
        # Wrap all the model parameters with the time_dependent function.
        args = map(time_dependent, args)
        kwargs = {key: time_dependent(value) for key, value in kwargs.items()}
        return model(*args, **kwargs)

    return wrapper


def power_law_integral(norm: float, index: float, emin: float, emax: float) -> float:
    """Integral of a power law between two energies.
    """
    if index == 1.:
        return norm * np.log(emax / emin)
    else:
        return norm / (1. - index) * (np.power(emax, 1. - index) - np.power(emin, 1. - index))


@spectral_model
def power_law(norm: float | Callable, index: float | Callable) -> Callable:
    """Simple power law.
    """
    return lambda E, t=None: norm(t) * np.power(E, -index(t))


@spectral_model
def power_law_exp_cutoff(norm: float | Callable, index: float | Callable,
                         cutoff_energy: float | Callable) -> Callable:
    """Power law with an exponential cutoff.
    """
    return lambda E, t=None: norm(t) * np.power(E, -index(t)) * np.exp(-E / cutoff_energy(t))


def betaprime_pulse(amplitude: float, onset_time: float, peak_time: float,
                    decay_index: float, rise_index: float = 2.) -> Callable:
    """Asymmetric pulse with power-law rise and decay.

    This is a simple factory for pulse models that rise and decay according to power
    laws, and it is essentially a beta prime distribution, although the precise
    parametrization is somewhat different from the standard one you find on wikipedia.

    Arguments
    ---------
    amplitude : float
        Amplitude of the pulse, i.e., the value of the function at the peak time.

    onset_time : float
        Time at which the pulse starts rising.

    peak_time : float
        Time at which the pulse reaches its maximum value.

    decay_index : float
        Index of the power-law decay.

    rise_index : float, optional
        Index of the power-law rise. Default is 2.0. Note that, since both the onset
        and the peak time are specified, this has relatively little effect on the
        shape.
    """
    def evaluate(t):
        u = np.maximum((np.asarray(t) - onset_time) / (peak_time - onset_time), 0.)
        return amplitude * u**rise_index * \
            ((rise_index + decay_index) / \
             (decay_index + rise_index * u))**(rise_index + decay_index)

    return evaluate