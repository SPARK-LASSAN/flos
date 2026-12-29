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

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum

import matplotlib
import numpy as np
from aptapy.plotting import AbstractPlottable, plt, setup_axes
from matplotlib.colors import LogNorm
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

from .typing import ArrayLike



class InterpolationMode(Enum):

    """Enum class for the flux interpolation methods.
    """

    LIN = "lin"
    LOG = "log"
    LOG1P = "log1p"

    def forward(self, flux, scale=1.):
        """Transform the physical flux into interpolation coordinates.
        """
        match self:
            case InterpolationMode.LIN:
                return flux
            case InterpolationMode.LOG:
                return np.log(flux)
            case InterpolationMode.LOG1P:
                return np.log1p(flux / scale)

    def inverse(self, value, scale=1.):
        """Recover the physical flux from interpolation coordinates.
        """
        match self:
            case InterpolationMode.LIN:
                return value
            case InterpolationMode.LOG:
                return np.exp(value)
            case InterpolationMode.LOG1P:
                return scale * np.expm1(value)



class LightCurve(AbstractPlottable):

    """Base class describing an energy-integrated light curve.
    """

    xlabel = "Time [s]"

    def __init__(self, times: ArrayLike, values: ArrayLike) -> None:
        """Constructor.
        """
        self._times = np.asarray(times, dtype=float)
        self._values = np.asarray(values, dtype=float)
        self._pdf = PchipInterpolator(self._times, self._values, extrapolate=False)

    @property
    def tmin(self):
        return self._times[0]

    @property
    def tmax(self):
        return self._times[-1]

    def __call__(self, t):
        """Evaluate the light curve.
        """
        return self._pdf(t)

    def _render(self, axes: matplotlib.axes.Axes, **kwargs) -> None:
        """Overloaded method necessary for the AbstractPlottable aptapy interface.
        """
        axes.plot(self._times, self._values, **kwargs)



class SourceLightCurve(LightCurve):
    """Time-dependent photon flux.
    """

    ylabel = r"Photon flux [cm$^{-2}$ s$^{-1}$]"


class CountLightCurve(LightCurve):
    """Time-dependent count rate.
    """

    ylabel = r"Count rate [s$^{-1}$]"

    def __init__(self, times: ArrayLike, values: ArrayLike) -> None:
        """Constructor.
        """
        super().__init__(times, values)
        self._cdf = self._pdf.antiderivative()
        # Think about whether we want to use the same time grid as the light
        # curve or a finer one.
        t = np.linspace(self.tmin, self.tmax, 1000)
        self._ppf = PchipInterpolator(self._cdf(t), t, extrapolate=False)

    def rvs(self, rng: np.random.Generator | None = None):
        """Generate random times from the count light curve.
        """
        if rng is None:
            rng = np.random.default_rng()
        mu = self._cdf(self.tmax)
        n = rng.poisson(mu)
        u = rng.uniform(0., mu, size=n)
        u.sort()
        return self._ppf(u)


class InterpolatedSurface(AbstractPlottable):

    """Base class representing a 2-dimensional interpolated surface in the
    energy-time plane.
    """

    xlabel = "Time [s]"
    ylabel = "Energy [keV]"

    def __init__(self, energies: ArrayLike, times: ArrayLike, values: ArrayLike | Callable,
                 interpolation: InterpolationMode = InterpolationMode.LOG,
                 kx: int = 1, ky: int = 1) -> None:
        """Constructor.

        Arguments
        ---------
        energies : array-like
            The array of energy values (in keV), of shape (Ne,).

        times : array-like
            The array of time values (in s), of shape (Nt,).

        values : array-like or callable
            The actual values to be interpolated. This can be either an array of
            shape (Ne, Nt) or a callable that takes two arguments (energy and time)
            and returns the appropriate array of flux values.

        interpolation : InterpolationMode, optional
            The interpolation method to use for the flux. Options are: linear
            (InterpolationMode.LIN), logarithmic (InterpolationMode.LOG) and
            log1p (InterpolationMode.LOG1P).

        kx : int, optional
            The degree of the spline in the energy dimension. Default is 1 (linear).

        ky : int, optional
            The degree of the spline in the time dimension. Default is 1 (linear).
        """
        self._energies = np.asarray(energies)
        self._times = np.asarray(times)
        # If the values are provided as a callable, evaluate it on the grid defined
        # by energies and times.
        if callable(values):
            self._values = values(self._energies[:, None], self._times[None, :])
        else:
            self._values = np.asarray(values)
        # Check that the dimensions match.
        if self._values.shape != (len(self._energies), len(self._times)):
            raise ValueError("Values shape does not match energy and time edges")
        self._interpolation = interpolation
        self._interpolation_scale = 1.e-12 * np.max(self._values) or 1.
        # Build the actual spline. Note we are doing a linear interpolation in
        # time and a logarithmic interpolation in energy and flux.
        x = np.log(self._energies)
        y = self._times
        z = self._interpolation.forward(self._values, scale=self._interpolation_scale)
        # Note we favor composition over inheritance here, since we are not
        # reimplementing all the general machinery for integrals and derivatives
        # of bivariate splines.
        self._spline = RectBivariateSpline(x, y, z, kx=kx, ky=ky)

    def __call__(self, E: ArrayLike, t: ArrayLike, grid: bool = False) -> np.ndarray:
        """Overloaded method.

        Arguments
        ---------
        E : array-like
            The energy values (in keV) at which to evaluate the spectrum.

        t : array-like
            The time values (in s) at which to evaluate the spectrum.

        grid : bool, optional
            If True, the output will be a 2D array with shape (len(E), len(t)),
            representing the flux at each combination of energy and time.

        Returns
        -------
        flux : ndarray
            The interpolated flux values (in cm^-2 s^-1 keV^-1) at the specified
            energies and times.
        """
        val = self._spline(np.log(E), t, grid=grid)
        return self._interpolation.inverse(val, scale=self._interpolation_scale)

    def _render(self, axes: matplotlib.axes.Axes, **kwargs) -> None:
        """Overloaded method necessary for the AbstractPlottable aptapy interface.

        Arguments
        ---------
        axes : matplotlib.axes.Axes
            The axes to plot on.

        kwargs : keyword arguments
            Additional keyword arguments.
        """
        kwargs.setdefault("shading", "gouraud")
        kwargs.setdefault("cmap", "hot")
        kwargs.setdefault("norm", LogNorm())
        mesh = axes.pcolormesh(self._times, self._energies, self._values, **kwargs)
        setup_axes(axes, logy=True)
        plt.colorbar(mesh, ax=axes, label=self.zlabel)

    @abstractmethod
    def light_curve(self) -> LightCurve:
        """Return the light curve integrated over the full energy range.
        """


class SourceSpectrum(InterpolatedSurface):

    """Class describing a time-dependent source spectrum.
    """

    zlabel = r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]"

    def light_curve(self) -> SourceLightCurve:
        """Return the light curve integrated over the full energy range.
        """
        # Integrate over energy using the trapezoidal rule.
        integrated_values = trapezoid(self._values, self._energies, axis=0)
        return SourceLightCurve(self._times, integrated_values)



class CountSpectrum(InterpolatedSurface):

    """Class describing a time-dependent count spectrum.
    """

    zlabel = r"Count rate [s$^{-1}$ keV$^{-1}$]"

    @classmethod
    def from_source(cls, source: SourceSpectrum, effective_area: Callable):
        """Construct a CountSpectrum from a SourceSpectrum and an effective area.

        Arguments
        ---------
        source : SourceSpectrum
            The source spectrum to convert.

        effective_area : callable
            A function that takes energy (in keV) as input and returns the effective
            area (in cm^2) at that energy.

        Returns
        -------
        CountSpectrum
            The resulting count spectrum.
        """
        # Evaluate the effective area on the energy grid of the source spectrum.
        # We need to put some thought into how we want to assemble the
        # energy grid for the multiplication, here.
        aeff = effective_area(source._energies)
        # Multiply the source flux by the effective area to get the count rate.
        values = source._values * aeff[:, None]
        return cls(source._energies, source._times, values,
                   interpolation=source._interpolation)

    def light_curve(self) -> CountLightCurve:
        """Return the light curve integrated over the full energy range.
        """
        # Integrate over energy using the trapezoidal rule.
        integrated_values = trapezoid(self._values, self._energies, axis=0)
        return CountLightCurve(self._times, integrated_values)

    def rvs(self, rng: np.random.Generator | None = None):
        """Generate random variates from the count spectrum.

        Returns
        -------
        rvs : ndarray
            Random variates drawn from the count spectrum.
        """
        if rng is None:
            rng = np.random.default_rng()
        t = self.light_curve().rvs(rng=rng)
        return t