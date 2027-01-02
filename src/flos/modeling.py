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
from collections.abc import Mapping, Iterator
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import Callable

import numpy as np
from scipy.integrate import quad

from ._typing import ArrayLike
from .irf import IRF
from .response import InstrumentResponse
from .spec import InterpolationMode



@dataclass(frozen=True, kw_only=True)
class AbstractPulse(ABC):

    """Abstract base class for pulse models.

    A pulse is characterized by an onset time, a peak time and a peak amplitude.
    The pulse vanishes before its onset and attains its maximum at the peak time.
    Its amplitude scales linearly with peak_amplitude.
    The pulse is assumed to be nonnegative and integrable over its entire
    support, so that its total fluence is finite.

    Concrete subclasses must implement __call__() and may provide an
    analytical implementation of integral().
    """

    onset_time: float
    peak_time: float
    peak_amplitude: float

    def __post_init__(self) -> None:
        """Validate the pulse parameters.
        """
        # Note we are looping over fields of the dataclass to ensure that all
        # parameters are finite---this automatically includes all the additional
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
                     tmax: float = np.inf, **kwargs) -> "AbstractPulse":
        """Construct a pulse model with a prescribed fluence.

        The peak amplitude is determined by integrating a unit-amplitude pulse
        over the specified time interval and rescaling it to the desired fluence.
        This assumes that the pulse profile depends linearly on its peak amplitude.

        By default, the normalization refers to the total fluence integrated
        from the pulse onset to infinity.

        Arguments
        ---------
        fluence : float
            The desired fluence of the pulse.

        tmin : float
            The start time for the fluence calculation (default is the onset time).

        tmax : float
            The end time for the fluence calculation (default is infinite).

        kwargs : dict
            Additional keyword arguments to pass to the pulse constructor.

        Returns
        -------
        AbstractPulse
            An instance of a subclass of AbstractPulse with the specified fluence.
        """
        if not np.isfinite(fluence) or fluence < 0.:
            raise ValueError(f"Fluence must be finite and nonnegative, got {fluence}")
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

    def integral(self, tmin: float, tmax: float) -> float:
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

        Returns
        -------
        float
            The integral of the pulse between `tmin` and `tmax`.
        """
        # Keep in mind that the pulse is assumed to be zero before its onset time.
        if tmax <= self.onset_time:
            return 0.
        tmin = max(tmin, self.onset_time)
        # If the peak time is within the integration interval, split the integral
        # into two parts to avoid numerical issues at the peak and ensure better
        # accuracy when integrating short pulses all the way to infinity.
        if tmin < self.peak_time < tmax:
            return (quad(self, tmin, self.peak_time)[0] + quad(self, self.peak_time, tmax)[0])
        return quad(self, tmin, tmax)[0]

    @cached_property
    def fluence(self) -> float:
        """Return the total fluence of the pulse.
        """
        return self.integral(self.onset_time, np.inf)




SpectralParameter = float | Callable


def time_dependent(parameter: SpectralParameter, name: str) -> Callable:
    """Promote a scalar or time-dependent parameter to a callable.
    """
    # For a constant value, return a small anonymous function.
    if not callable(parameter):
        return lambda t=None: parameter

    def wrapper(t=None):
        # This is handling the case of a time-dependent parameter with no time argument.
        if t is None:
            raise ValueError(f"Spectral parameter '{name}' requires a time argument")
        return parameter(t)

    return wrapper


def spectral_model(cls):
    """Create an immutable, keyword-only spectral model.
    """
    return dataclass(frozen=True, kw_only=True)(cls)


@spectral_model
class AbstractSpectralModel(ABC):

    """Abstract base class for analytical spectral models.
    """

    def __post_init__(self):
        """Create callable counterparts of the spectral parameters.
        """
        for field in fields(self):
            value = getattr(self, field.name)
            parameter = time_dependent(value, field.name)
            object.__setattr__(self, f"_{field.name}", parameter)

    @abstractmethod
    def __call__(self, E: ArrayLike, t: ArrayLike | None = None) -> ArrayLike:
        """Evaluate the differential photon flux.
        """



@dataclass
class ModelComponent:

    """Class representing a single component of a composite source model.
    """

    name: str
    spectrum: AbstractSpectralModel
    time_grid: np.ndarray
    energy_grid: np.ndarray = field(default_factory=IRF.default_energy_grid)
    interpolation: InterpolationMode = InterpolationMode.LOG1P
    response: InstrumentResponse = field(default_factory=InstrumentResponse.default)



class CompositeModel(Mapping[str, ModelComponent]):

    """Collection of named emission components.
    """

    def __init__(self, *components: ModelComponent) -> None:
        """Construct a composite model from a list of components.
        """
        self._components = {}
        for component in components:
            self.add(component)

    def add(self, component: ModelComponent) -> None:
        """Add a component to the model.
        """
        if component.name in self._components:
            raise ValueError(f"Duplicate component name: {component.name}")
        self._components[component.name] = component

    def __getitem__(self, name: str) -> ModelComponent:
        """Retrieve a component by name.
        """
        return self._components[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the components.
        """
        return iter(self._components)

    def __len__(self) -> int:
        """Return the number of components in the composite model.
        """
        return len(self._components)
