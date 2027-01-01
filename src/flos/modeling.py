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

"""Temporal and spectral modeling facilities.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property

import numpy as np
from scipy.integrate import quad

from ._typing import ArrayLike



@dataclass(frozen=True, kw_only=True)
class AbstractPulse(ABC):

    """Abstract base class for pulse models.
    """

    onset_time: float
    peak_time: float
    peak_amplitude: float

    def __post_init__(self):
        """Validate the pulse parameters.
        """
        # Note we are looping over fields of the dataclass to ensure that all
        # parameters are finite---this automatically includes all the additional \
        # parameters defined in subclasses.
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value):
                raise ValueError(f"{field.name} must be finite, got {value}")
        if self.onset_time >= self.peak_time:
            raise ValueError("Peak time must follow onset time")
        if self.peak_amplitude < 0.:
            raise ValueError("Peak amplitude must be nonnegative")

    @property
    def rise_time(self) -> float:
        """Return the time elapsed between pulse onset and maximum.
        """
        return self.peak_time - self.onset_time

    @classmethod
    def from_fluence(cls, fluence: float, tmin: float | None = None,
                     tmax: float = np.inf, **kwargs):
        """Construct a pulse model with a prescribed fluence.

        The peak amplitude is determined by integrating a unit-amplitude pulse
        over the specified time interval and rescaling it to the desired fluence.
        This assumes that the pulse profile depends linearly on its peak amplitude.

        Arguments
        ---------
        fluence : float
            The desired fluence of the pulse.

        tmin : float
            The start time for the fluence calculation.

        tmax : float
            The end time for the fluence calculation.

        kwargs : dict
            Additional keyword arguments to pass to the pulse constructor.

        Returns
        -------
        AbstractPulse
            An instance of a subclass of AbstractPulse with the specified fluence.
        """
        pulse = cls(peak_amplitude=1., **kwargs)
        if tmin is None:
            tmin = pulse.onset_time
        integral = pulse.integral(tmin, tmax)
        if not np.isfinite(integral) or integral <= 0.:
            raise ValueError("Cannot normalize the pulse over this interval")
        return replace(pulse, peak_amplitude=fluence / integral)

    @abstractmethod
    def __call__(self, t: ArrayLike) -> ArrayLike:
        """Evaluate the pulse model at a given time.
        """

    def integral(self, tmin: float, tmax: float,
                 points: Sequence[float] | None = None) -> float:
        """Compute the integral of the pulse between two times.

        This method uses numerical integration to compute the integral of
        the pulse model. Subclasses can override this method if an analytical
        solution is available.

        Arguments
        ---------
        tmin : float
            The start time for the integration.

        tmax : float
            The end time for the integration.

        points : Sequence[float], optional
            Specific points to include in the integration. This can be useful
            for ensuring that the integrator samples important features of the pulse.
            Note scipy.integrate.quad supports infinite integration bounds only if
            you do not supply breakpoints through points.

        Returns
        -------
        float
            The integral of the pulse between `tmin` and `tmax`.
        """
        return quad(self, tmin, tmax, points=points)[0]

    @property
    def fluence(self) -> float:
        """Return the total fluence of the pulse.
        """
        return self.integral(self.onset_time, np.inf)