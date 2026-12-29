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
from functools import wraps

import numpy as np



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


@spectral_model
def power_law(norm: float | Callable, index: float | Callable) -> Callable:
    """Simple power law.
    """
    return lambda E, t=None: norm(t) * np.power(E, -index(t))


def power_law_integral(norm: float, index: float, emin: float, emax: float) -> float:
    """Integral of a power law between two energies.
    """
    if index == 1.:
        return norm * np.log(emax / emin)
    else:
        return norm / (1. - index) * (np.power(emax, 1. - index) - np.power(emin, 1. - index))