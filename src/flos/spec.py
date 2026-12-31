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

from abc import abstractmethod
from collections.abc import Callable
from enum import Enum
from functools import cached_property

import matplotlib
import numpy as np
from aptapy.plotting import AbstractPlottable, plt, setup_axes
from matplotlib.colors import LogNorm
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.special import exprel

from ._typing import ArrayLike



class LightCurve(AbstractPlottable):

    """Base class describing an energy-integrated light curve.
    """

    xlabel = "Time [s]"

    def __init__(self, times: ArrayLike, values: ArrayLike) -> None:
        """Constructor.
        """
        self._times = np.asarray(times, dtype=float)
        self._values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(self._values) & (self._values >= 0.)):
            raise ValueError("Light curve values must be finite and nonnegative")
        self._interpolator = PchipInterpolator(self._times, self._values, extrapolate=False)
        self._cumulative = self._interpolator.antiderivative()

    @property
    def tstart(self) -> float:
        """Start time of the light curve.
        """
        return self._times[0]

    @property
    def tstop(self) -> float:
        """Stop time of the light curve.
        """
        return self._times[-1]

    def __call__(self, t):
        """Evaluate the light curve.
        """
        return self._interpolator(t)

    def _render(self, axes: matplotlib.axes.Axes, **kwargs) -> None:
        """Overloaded method necessary for the AbstractPlottable aptapy interface.
        """
        t = np.linspace(self.tstart, self.tstop, 1000)
        t = np.union1d(t, self._times)
        axes.plot(t, self(t), **kwargs)

    def integral(self, t1: float | None = None, t2: float | None = None) -> float:
        """Integrate the light curve over a given time interval.
        """
        t1 = self.tstart if t1 is None else t1
        t2 = self.tstop if t2 is None else t2
        return float(self._cumulative(t2) - self._cumulative(t1))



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
        # Think about whether we want to use the same time grid as the light
        # curve or a finer one. Also note that this might be done via a vectorized
        # bisection with no need of arbitrary grids, and this approach would naturally
        # handle intervals with zero flux.
        t = np.linspace(self.tstart, self.tstop, 1000)
        self._inverse_cumulative = PchipInterpolator(self._cumulative(t), t, extrapolate=False)

    def sample(self, rng: np.random.Generator | None = None):
        """Generate random times from the count light curve.

        Note this is only implemented for the count light curve, since for a source
        light curve the integral over time has the physical units of cm^-2.
        """
        if rng is None:
            rng = np.random.default_rng()
        mu = self.integral()
        n = rng.poisson(mu)
        u = rng.uniform(0., mu, size=n)
        u.sort()
        return self._inverse_cumulative(u)



class InterpolationMode(Enum):

    """Enum class for the flux interpolation methods.
    """

    LIN = "lin"
    LOG = "log"
    LOG1P = "log1p"

    def forward(self, values, scale=1.):
        """Transform the physical flux into interpolation coordinates.
        """
        match self:
            case InterpolationMode.LIN:
                return values
            case InterpolationMode.LOG:
                return np.log(values)
            case InterpolationMode.LOG1P:
                return np.log1p(values / scale)

    def inverse(self, values, scale=1.):
        """Recover the physical flux from interpolation coordinates.
        """
        match self:
            case InterpolationMode.LIN:
                return values
            case InterpolationMode.LOG:
                return np.exp(values)
            case InterpolationMode.LOG1P:
                return scale * np.expm1(values)

    def integrate(self, energies, values, scale=1.):
        """Integrate over consecutive energy intervals.

        Assumes piecewise-linear interpolation in the transformed energy and value
        coordinates.

        Arguments
        ---------
        energies : array-like
            The array of energies, of shape (Ne,).

        values : array-like
            The array of values, of shape (Ne, Nt).

        scale : float, optional
            The scale factor used for the LOG1P interpolation mode. Default is 1.

        Returns
        -------
        ndarray
            Integrated values of shape (Ne - 1, Nt).
        """
        E = np.asarray(energies, dtype=float)[:, None]
        F = np.asarray(values, dtype=float)
        dE = np.diff(E, axis=0)
        dx = np.diff(np.log(E), axis=0)
        match self:
            case InterpolationMode.LIN:
                slope = np.diff(F, axis=0) / dx
                return F[:-1] * dE + slope * (E[1:] * dx - dE)
            case InterpolationMode.LOG:
                y = E * F
                dy = np.diff(np.log(y), axis=0)
                return y[:-1] * dx * exprel(dy)
            case InterpolationMode.LOG1P:
                y = E * (F + scale)
                dy = np.diff(np.log(y), axis=0)
                integral = y[:-1] * dx * exprel(dy) - scale * dE
                # Note this is not numerically stable and  might produce spurious
                # negative values below the interpolation scale. Since the input flux
                # is validated and nonnegative, we resort to brute force, here.
                return np.maximum(integral, 0.)


class InterpolatedSurface(AbstractPlottable):

    """Base class representing a 2-dimensional interpolated surface in the
    energy-time plane.
    """

    xlabel = "Time [s]"
    ylabel = "Energy [keV]"

    def __init__(self, energies: ArrayLike, times: ArrayLike, values: ArrayLike | Callable,
                 interpolation: InterpolationMode = InterpolationMode.LOG1P) -> None:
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
        self._interpolator = RectBivariateSpline(x, y, z, kx=1, ky=1)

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
        val = self._interpolator(np.log(E), t, grid=grid)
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

    @cached_property
    def _energy_integrals(self) -> np.ndarray:
        """Integral over consecutive energy intervals.
        """
        assert np.all(self._values >= 0.), "Cannot integrate a negative flux"
        return self._interpolation.integrate(
            self._energies, self._values, self._interpolation_scale
        )

    @property
    @abstractmethod
    def light_curve(self) -> LightCurve:
        """Return the light curve integrated over the full energy range.
        """


class SourceSpectrum(InterpolatedSurface):

    """Class describing a time-dependent source spectrum.
    """

    zlabel = r"Flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]"

    @cached_property
    def light_curve(self) -> SourceLightCurve:
        """Return the light curve integrated over the full energy range.
        """
        return SourceLightCurve(self._times, self._energy_integrals.sum(axis=0))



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

    @cached_property
    def light_curve(self) -> CountLightCurve:
        """Return the light curve integrated over the full energy range.
        """
        return CountLightCurve(self._times, self._energy_integrals.sum(axis=0))

    @cached_property
    def _energy_cdf(self) -> np.ndarray:
        """Return the conditional energy CDF at each time node.
        """
        cdf = np.pad(np.cumsum(self._energy_integrals, axis=0), ((1, 0), (0, 0)))
        if np.any(cdf[-1] <= 0.):
            raise ValueError("Cannot normalize a zero-rate spectrum")
        return cdf / cdf[-1]

    @cached_property
    def _energy_ppf(self) -> RectBivariateSpline:
        """Build the energy ppf.
        """
        u = np.linspace(0., 1., 1001)
        logE = np.log(self._energies)
        ppf = np.empty((len(u), len(self._times)))
        for j, cdf in enumerate(self._energy_cdf.T):
            ppf[:, j] = np.interp(u, cdf, logE)
        return RectBivariateSpline(u, self._times, ppf, kx=1, ky=1)

    def sample(self, rng: np.random.Generator | None = None):
        """Generate random variates from the count spectrum.

        Returns
        -------
        rvs : ndarray
            Random variates drawn from the count spectrum.
        """
        if rng is None:
            rng = np.random.default_rng()
        t = self.light_curve.sample(rng=rng)
        u = rng.random(np.shape(t))
        E = np.exp(self._energy_ppf.ev(u, t))
        return t, E