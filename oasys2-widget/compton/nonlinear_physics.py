"""
Non-linear (multi-harmonic) laser-electron Thomson/Compton source physics,
ported faithfully from the Java ``NonLinearThomsonSource``.

The non-linear single-electron model carries the laser intensity ``I(r)``
through every spectral quantity, so (unlike the linear :class:`ThompsonSource`)
the spectral flux/polarization are *not* separable from the spatial overlap.
The ray-generation path therefore performs a longitudinal *time integral* of
``flux x electron_lSpatial x laser_lSpatial`` for every rejection trial (see
:meth:`direction_frequency_volume_flux_no_spread`), while the *brilliance*
methods additionally integrate along the observation direction.

This class subclasses :class:`compton.physics.ThompsonSource` to reuse the
Sobol sampling, Stokes->Jones conversion, 3-D rotation and ray-layout
infrastructure, overriding only the physics that differs in the non-linear
case.  Compton recoil is always included (there is no ``use_compton`` toggle in
the non-linear model).
"""

import numpy

from .electron_bunch import ElectronBunch, E, MC2
from .laser_pulse import LaserPulse, HC, C
from .integrator import AdaptiveLegendreGaussIntegrator, MaxCountExceeded
from .physics import ThompsonSource, _sobol_points
from . import fourier_integrator

__all__ = ["NonLinearThompsonSource"]

# Saturating potential in the code's CGS/SI conventions (encodes A_s = m_e c / e).
AS = 1.704509e3

# Fixed node count for the vectorized Fourier integrator used by the batched ray
# sampler (well above the integrand bandwidth at the default working point, so it
# reproduces the adaptive result to machine precision).
_FOURIER_N = 128

# Fixed Gauss-Legendre nodes for the vectorized time integral (the time
# integrand is a smooth Gaussian product centred in the integration interval).
_GL_TIME_X, _GL_TIME_W = numpy.polynomial.legendre.leggauss(32)


def _cross(a, b):
    """Vectorized 3-D cross product for (M, 3) arrays (or single vectors)."""
    a = numpy.asarray(a, dtype=float)
    b = numpy.asarray(b, dtype=float)
    if a.ndim == 1:
        return numpy.array([a[1] * b[2] - a[2] * b[1],
                            a[2] * b[0] - a[0] * b[2],
                            a[0] * b[1] - a[1] * b[0]])
    return numpy.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                        a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


class NonLinearThompsonSource(ThompsonSource):
    """Non-linear Thomson/Compton source (port of ``NonLinearThomsonSource``).

    Parameters
    ----------
    laser_pulse : LaserPulse
    electron_bunch : ElectronBunch
    seed : int
    order_number : int
        The non-linear harmonic order number (>= 1).
    """

    AS = AS

    def __init__(self, laser_pulse=None, electron_bunch=None, seed=1234567,
                 order_number=1):
        super().__init__(laser_pulse, electron_bunch, seed=seed)
        self.order_number = int(order_number)
        self.sets_intensity()

    # ------------------------------------------------------------------ #
    # saturating intensity                                                #
    # ------------------------------------------------------------------ #

    def gets_intensity(self):
        """The saturating (critical) laser intensity in W/m^2."""
        return self.s_intensity

    def sets_intensity(self):
        """Set the saturating intensity for the current photon energy, W/m^2."""
        k = self.lp.photonenergy / HC
        self.s_intensity = 1e-5 * C * k * k * AS * AS / 8.0 / numpy.pi

    # ------------------------------------------------------------------ #
    # source density (non-linear volume flux)                             #
    # ------------------------------------------------------------------ #

    def volume_flux(self, x, y, z):
        """Normalised 3-D Gaussian source density (non-linear sign convention).

        Differs from the linear ``volume_flux`` only in the delay sign and the
        transformed-coordinate definition (``z' = -cs*z - sn*y``); both cancel
        to the same density at zero delay.
        """
        lp, eb = self.lp, self.eb
        length = numpy.sqrt(lp.length * lp.length + eb.length * eb.length)
        sn = lp.direction[1]
        cs = lp.direction[2]
        x0, y0, z0 = eb.shift[0], eb.shift[1], eb.shift[2]
        r1x = x
        r1y = -sn * z + cs * y
        r1z = -cs * z - sn * y
        k = ((z - r1z - z0 + lp.delay) / length) ** 2 \
            + (x - x0) ** 2 / eb.get_x_width2(z - z0) \
            + (y - y0) ** 2 / eb.get_y_width2(z - z0) \
            + (r1x ** 2 + r1y ** 2) / lp.get_width2(r1z)
        u = 2.0 / numpy.pi ** 1.5 * numpy.sqrt((lp.get_width2(0.0) + eb.get_x_width2(0.0))
                                               * (lp.get_width2(0.0) + eb.get_y_width2(0.0))) \
            / length / lp.get_width2(r1z) / eb.get_x_width(z - z0) / eb.get_y_width(z - z0) * numpy.exp(-k)
        return numpy.where(numpy.isfinite(u), u, 0.0)

    # ------------------------------------------------------------------ #
    # directional energy / flux                                           #
    # ------------------------------------------------------------------ #

    def direction_energy_basic(self, n, v, gamma, inten):
        mv = numpy.sqrt(1.0 - 1.0 / gamma / gamma)
        pr = numpy.dot(n, v)
        csphi = numpy.dot(v, self.lp.direction)
        M = inten / self.s_intensity * (1.0 + pr) * (1.0 - mv) / 4.0
        return self.order_number * (1.0 + csphi * mv) * self.lp.photonenergy \
            / (1.0 - pr * mv + M + self.lp.photonenergy / self._MC2_SI / self.eb.gamma * (1.0 + pr))

    def direction_energy(self, n, v):
        return self.direction_energy_basic(n, v, self.eb.gamma,
                                           self.lp.get_average_intensity())

    def direction_flux(self, n, v):
        return self.direction_flux_basic(n, v, self.direction_energy(n, v),
                                         self.eb.gamma, self.lp.get_average_intensity())

    # ------------------------------------------------------------------ #
    # energy -> gamma mapping                                             #
    # ------------------------------------------------------------------ #

    def calculate_gamma(self, n, v, e, inten):
        th2 = (1.0 - numpy.dot(n, v)) * 2.0
        csphi = numpy.dot(v, self.lp.direction)
        ac = self.lp.photonenergy / self._MC2_SI
        koef = 2.0 * (1.0 + csphi) * self.lp.photonenergy * self.order_number / e - th2
        rho = inten / self.s_intensity / 2.0
        ac = ac / numpy.sqrt(1.0 + rho)
        return numpy.sqrt(1.0 + rho) * (2.0 * ac + numpy.sqrt(4.0 * ac * ac + koef)) / koef

    def calculate_gamma_derivative(self, n, v, e, inten):
        csphi = numpy.dot(v, self.lp.direction)
        ac = self.lp.photonenergy / self._MC2_SI
        rho = inten / self.s_intensity / 2.0
        ac = ac / numpy.sqrt(1.0 + rho)
        gamma = self.calculate_gamma(n, v, e, inten) / numpy.sqrt(1.0 + rho)
        fqratio = e / self.order_number / self.lp.photonenergy
        return fqratio / (1.0 + csphi) / gamma ** 3 * (1.0 + 2.0 * gamma * ac)

    # ------------------------------------------------------------------ #
    # polarization branch (fixed for the laser)                           #
    # ------------------------------------------------------------------ #

    def _polarization_branch(self):
        """Return the [B0, B1] polarization pair for the fixed laser state, or
        ``None`` if the field is not fully/partially polarized along one
        component (the phase-averaging case)."""
        K1 = self.lp.get_ka1()
        K2 = self.lp.get_ka2()
        A1 = self.lp.get_a1()
        A2 = self.lp.get_a2()
        if K1[0] == 0 and K2[0] == 0:
            return [A1[1], A2[1]]
        if K1[1] == 0 and K2[1] == 0:
            return [A1[0], A2[0]]
        return None

    # ------------------------------------------------------------------ #
    # non-linear flux (single-electron)                                   #
    # ------------------------------------------------------------------ #

    def direction_flux_basic_auxiliary(self, cf1, cf2, intratio, n, B):
        K1 = numpy.dot(B[0], B[0])
        K2 = numpy.dot(B[1], B[1])
        result = 0.0
        if K1 != 0 or K2 != 0:
            a1 = cf1 * numpy.dot(n, B[0])
            a2 = cf1 * numpy.dot(n, B[1])
            a3 = cf2 * (K1 - K2)
            f = fourier_integrator.integrate_adaptive(self.order_number, a1, a2, a3,
                                                      self.precision / 100.0)
            result = ((f[0] * f[0] + f[1] * f[1]) * (1.0 / intratio + (K1 + K2) / 2.0)
                      - (f[2] * f[2] + f[3] * f[3]) * K1
                      - (f[4] * f[4] + f[5] * f[5]) * K2
                      + (f[6] * f[0] + f[7] * f[1]) * (K1 - K2) / 2.0)
        return result if numpy.isfinite(result) else 0.0

    def direction_flux_basic(self, n, v, e, gamma, inten):
        if gamma < 1:
            return 0.0
        gamma2 = gamma * gamma
        mv = numpy.sqrt(1.0 - 1.0 / gamma2)
        pr = numpy.dot(n, v)
        intratio = inten / self.s_intensity
        M = intratio * (1.0 + pr) / 4.0 * (1.0 - mv)
        coef1 = e / self.lp.photonenergy * numpy.sqrt(intratio) / (1.0 + mv) / gamma
        coef2 = e / self.lp.photonenergy * intratio * (1.0 + pr) / (gamma * (1.0 + mv)) ** 2 / 8.0
        coef3 = -self.total_flux * self.order_number * 3.0 / 2.0 / numpy.pi \
            / ((1.0 - pr * mv) * (1.0 + M)) ** 2 / gamma2
        B = self._polarization_branch()
        if B is not None:
            result = coef3 * self.direction_flux_basic_auxiliary(coef1, coef2, intratio, n, B)
        else:
            result = coef3 * self._flux_phase_average(coef1, coef2, intratio, n)
        return result if numpy.isfinite(result) else 0.0

    def _flux_phase_average(self, cf1, cf2, intratio, n):
        def func(phase):
            B = self.lp.get_phase_weighted_polarization_vectors2(phase)
            return self.direction_flux_basic_auxiliary(cf1, cf2, intratio, n, B)
        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        try:
            return integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                        -numpy.pi, numpy.pi) / 2.0 / numpy.pi
        except MaxCountExceeded:
            return 0.0

    # ------------------------------------------------------------------ #
    # non-linear polarization (single-electron)                           #
    # ------------------------------------------------------------------ #

    def direction_polarization_basic_auxiliary(self, cf1, cf2, intratio, n, B, gamma, v):
        gamma2 = gamma * gamma
        mv = numpy.sqrt(1.0 - 1.0 / gamma2)
        pr = numpy.dot(n, v)
        sq = numpy.sqrt(1.0 - pr * pr)
        sqrtratio = numpy.sqrt(intratio)
        e0 = _cross(numpy.array([1.0, 0.0, 0.0]), n)
        e0 = e0 / numpy.linalg.norm(e0)
        if sq != 0:
            e1 = _cross(n, v)
            e1 = e1 / numpy.linalg.norm(e1)
        else:
            e1 = e0
        e2 = _cross(n, e1)
        result = numpy.zeros(4)
        K1 = numpy.dot(B[0], B[0])
        K2 = numpy.dot(B[1], B[1])
        if K1 != 0 or K2 != 0:
            a1 = cf1 * numpy.dot(n, B[0])
            a2 = cf1 * numpy.dot(n, B[1])
            a3 = cf2 * (K1 - K2)
            f = fourier_integrator.integrate_adaptive(self.order_number, a1, a2, a3,
                                                      self.precision)
            pol1 = numpy.zeros(2)
            pol2 = numpy.zeros(2)
            e1B0 = numpy.dot(e1, B[0])
            e1B1 = numpy.dot(e1, B[1])
            e2B0 = numpy.dot(e2, B[0])
            e2B1 = numpy.dot(e2, B[1])
            pol1[0] = -e1B0 * f[2] - e1B1 * f[4]
            pol2[0] = -e1B0 * f[3] - e1B1 * f[5]
            pol1[1] = gamma * (mv - intratio * (K1 + K2) / 4.0 / gamma2 / (1.0 + mv)) * sq * f[0] / sqrtratio \
                + (e2B0 * f[2] + e2B1 * f[4]) - sqrtratio * (K1 - K2) / 4.0 / gamma / (1.0 + mv) * f[6] * sq
            pol2[1] = gamma * (mv - intratio * (K1 + K2) / 4.0 / gamma2 / (1.0 + mv)) * sq * f[1] / sqrtratio \
                + (e2B0 * f[3] + e2B1 * f[5]) - sqrtratio * (K1 - K2) / 4.0 / gamma / (1.0 + mv) * f[7] * sq
            T = self.get_2d_transform(v, n)
            pol1 = T.T @ pol1
            pol2 = T.T @ pol2
            result[0] = (pol1[0] ** 2 + pol2[0] ** 2 + pol1[1] ** 2 + pol2[1] ** 2) / 2.0
            result[1] = pol1[0] * pol1[1] + pol2[0] * pol2[1]
            result[2] = pol2[0] * pol1[1] - pol1[0] * pol2[1]
            result[3] = (pol1[0] ** 2 + pol2[0] ** 2 - pol1[1] ** 2 - pol2[1] ** 2) / 2.0
        for i in range(4):
            if not numpy.isfinite(result[i]) or not numpy.isfinite(result[0]) or result[0] == 0:
                result[i] = 0.0
        return result

    def get_2d_transform(self, v, n):
        vn = numpy.dot(v, n)
        norm = numpy.sqrt((1.0 - vn * vn) * (1.0 - n[0] * n[0]))
        if norm != 0:
            cs = (v[0] - n[0] * vn) / norm
            sn = (n[1] * v[2] - n[2] * v[1]) / norm
        else:
            cs, sn = 1.0, 0.0
        return numpy.array([[cs, sn], [-sn, cs]])

    def _polarization_aux_full(self, cf1, cf2, intratio, n, gamma, v):
        """The pre-coef3 polarization 4-vector from the appropriate branch."""
        B = self._polarization_branch()
        if B is not None:
            return self.direction_polarization_basic_auxiliary(cf1, cf2, intratio, n, B, gamma, v)
        res = numpy.zeros(4)
        for s in range(4):
            res[s] = self._polarization_phase_average(cf1, cf2, intratio, gamma, n, v, s)
        return res

    def _polarization_phase_average(self, cf1, cf2, intratio, gamma, n, v, index):
        def func(phase):
            B = self.lp.get_phase_weighted_polarization_vectors2(phase)
            return self.direction_polarization_basic_auxiliary(cf1, cf2, intratio, n, B, gamma, v)[index]
        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        try:
            return integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                        -numpy.pi, numpy.pi) / 2.0 / numpy.pi
        except MaxCountExceeded:
            return 0.0

    def _polarization_coefs(self, n, v, e, gamma, inten):
        gamma2 = gamma * gamma
        mv = numpy.sqrt(1.0 - 1.0 / gamma2)
        pr = numpy.dot(n, v)
        intratio = inten / self.s_intensity
        M = intratio * (1.0 + pr) / 4.0 * (1.0 - mv)
        coef1 = e / self.lp.photonenergy * numpy.sqrt(intratio) / (1.0 + mv) / gamma
        coef2 = e / self.lp.photonenergy * intratio * (1.0 + pr) / (gamma * (1.0 + mv)) ** 2 / 8.0
        # Positive sign (polarization), unlike the flux coefficient.
        coef3 = self.total_flux * self.order_number * 3.0 / 2.0 / numpy.pi \
            / ((1.0 - pr * mv) * (1.0 + M)) ** 2 / gamma2
        return coef1, coef2, coef3, intratio

    def direction_polarization_basic(self, n, v, e, gamma, inten):
        if gamma < 1:
            return numpy.zeros(4)
        coef1, coef2, coef3, intratio = self._polarization_coefs(n, v, e, gamma, inten)
        result = self._polarization_aux_full(coef1, coef2, intratio, n, gamma, v) * coef3
        for i in range(4):
            if not numpy.isfinite(result[i]) or not numpy.isfinite(result[0]) or result[0] == 0:
                result[i] = 0.0
        return result

    def direction_polarization_basic_index(self, n, v, e, gamma, inten, index):
        if gamma == 0:
            return 0.0
        coef1, coef2, coef3, intratio = self._polarization_coefs(n, v, e, gamma, inten)
        result = coef3 * self._polarization_aux_full(coef1, coef2, intratio, n, gamma, v)[index]
        return 0.0 if (not numpy.isfinite(result) or (result == 0 and index == 0)) else result

    # ------------------------------------------------------------------ #
    # spectral flux / polarization, no spread                             #
    # ------------------------------------------------------------------ #

    def _direction_frequency_flux_no_spread(self, n, v, r, e):
        intensity = self.lp.get_average_intensity() if r is None else self.lp.get_intensity(r)
        gamma = self.calculate_gamma(n, v, e, intensity)
        if gamma < 1:
            return 0.0
        result = self.direction_flux_basic(n, v, e, gamma, intensity) \
            * self.eb.gamma_distribution(gamma) / self.calculate_gamma_derivative(n, v, e, intensity)
        return result if numpy.isfinite(result) else 0.0

    def _direction_frequency_polarization_no_spread(self, n, v, r, e):
        intensity = self.lp.get_average_intensity() if r is None else self.lp.get_intensity(r)
        gamma = self.calculate_gamma(n, v, e, intensity)
        factor = self.eb.gamma_distribution(gamma) / self.calculate_gamma_derivative(n, v, e, intensity)
        if numpy.isnan(gamma) or gamma == 0:
            return numpy.array([1.0, 0.0, 0.0, 0.0])
        return self.direction_polarization_basic(n, v, e, gamma, intensity) * factor

    def _direction_frequency_polarization_no_spread_index(self, n, v, r, e, index):
        intensity = self.lp.get_average_intensity() if r is None else self.lp.get_intensity(r)
        gamma = self.calculate_gamma(n, v, e, intensity)
        if numpy.isnan(gamma) or gamma <= 0:
            return 0.0
        return self.direction_polarization_basic_index(n, v, e, gamma, intensity, index) \
            * self.eb.gamma_distribution(gamma) / self.calculate_gamma_derivative(n, v, e, intensity)

    # ------------------------------------------------------------------ #
    # spread (emittance) Monte-Carlo / integral                           #
    # ------------------------------------------------------------------ #

    def _direction_frequency_flux_spread_monte_carlo(self, n, v0, r, e):
        samples = self.get_emittance_samples(self.np_emittance, 1)
        sigmax = self.eb.get_x_spread() / self.SQRT2
        sigmay = self.eb.get_y_spread() / self.SQRT2
        vx0, vy0 = v0[0], v0[1]
        total = 0.0
        for s in samples:
            x = vx0 + sigmax * s[0]
            y = vy0 + sigmay * s[1]
            z = numpy.sqrt(1 - x * x - y * y)
            tm = self._direction_frequency_flux_no_spread(n, numpy.array([x, y, z]), r, e)
            if numpy.isfinite(tm):
                total += tm
        res = total / len(samples)
        return res if numpy.isfinite(res) else 0.0

    def _direction_frequency_polarization_spread_monte_carlo(self, n, v0, r, e):
        samples = self.get_emittance_samples(self.np_emittance, 1)
        sigmax = self.eb.get_x_spread() / self.SQRT2
        sigmay = self.eb.get_y_spread() / self.SQRT2
        vx0, vy0 = v0[0], v0[1]
        res = numpy.zeros(4)
        for i in range(4):
            total = 0.0
            for s in samples:
                x = vx0 + sigmax * s[0]
                y = vy0 + sigmay * s[1]
                z = numpy.sqrt(1 - x * x - y * y)
                tm = self._direction_frequency_polarization_no_spread_index(
                    n, numpy.array([x, y, z]), r, e, i)
                if numpy.isfinite(tm):
                    total += tm
            res[i] = total / len(samples)
        for i in range(4):
            if not numpy.isfinite(res[i]) or not numpy.isfinite(res[0]) or res[0] <= 0:
                res[i] = 0.0
        return res

    # ------------------------------------------------------------------ #
    # direction / time integrals                                          #
    # ------------------------------------------------------------------ #

    def direction_integral_basic(self, r0, n, func, order_number):
        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        semiwidth = self.INT_RANGE * self.lp.length * self.lp.get_width(0) \
            / numpy.sqrt(self.lp.length ** 2 * (n[0] ** 2 + n[1] ** 2)
                         + self.lp.get_width2(0) * n[2] ** 2) / 2.0 / numpy.sqrt(order_number)
        try:
            u = integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                     numpy.linalg.norm(r0) - semiwidth,
                                     numpy.linalg.norm(r0) + semiwidth)
            return u if numpy.isfinite(u) else 0.0
        except MaxCountExceeded:
            return 0.0

    def time_integral_basic(self, r, n, func):
        rph = self.lp.get_transformed_coordinates(r)
        semilength = self.INT_RANGE * self.eb.length * self.lp.length \
            / numpy.sqrt(self.eb.length ** 2 + self.lp.length ** 2)
        shft = ((rph[2] - self.lp.delay) * self.eb.length ** 2
                + (r[2] - self.eb.shift[2]) * self.lp.length ** 2) \
            / (self.eb.length ** 2 + self.lp.length ** 2)
        zmin = -semilength + shft
        zmax = semilength + shft
        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        try:
            tmp = 2.0 * numpy.pi * numpy.sqrt((self.lp.get_width2(0.0) + self.eb.get_x_width2(0.0))
                                              * (self.lp.get_width2(0.0) + self.eb.get_y_width2(0.0))) \
                * integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func, zmin, zmax) \
                * self.lp.t_spatial_distribution(rph) * self.eb.t_spatial_distribution(r)
            return tmp if numpy.isfinite(tmp) else 0.0
        except MaxCountExceeded:
            return 0.0

    # ------------------------------------------------------------------ #
    # volume-weighted spectral quantities (used by ray generation)        #
    # ------------------------------------------------------------------ #

    def direction_frequency_volume_flux_no_spread(self, r, n, v, e):
        rph = self.lp.get_transformed_coordinates(r)

        def func(x):
            ree = numpy.array([r[0], r[1], r[2] - x])
            rphh = numpy.array([rph[0], rph[1], rph[2] - x])
            tmp = self._direction_frequency_flux_no_spread(n, v, rphh, e) \
                * self.eb.l_spatial_distribution(ree) * self.lp.l_spatial_distribution(rphh)
            return tmp if numpy.isfinite(tmp) else 0.0

        return self.time_integral_basic(r, n, func)

    def _volume_polarization_index(self, r, n, v, e, index):
        rph = self.lp.get_transformed_coordinates(r)

        def func(x):
            ree = numpy.array([r[0], r[1], r[2] - x])
            rphh = numpy.array([rph[0], rph[1], rph[2] - x])
            tmp = self._direction_frequency_polarization_no_spread_index(n, v, rphh, e, index) \
                * self.eb.l_spatial_distribution(ree) * self.lp.l_spatial_distribution(rphh)
            return tmp if numpy.isfinite(tmp) else 0.0

        return self.time_integral_basic(r, n, func)

    def direction_frequency_volume_polarization_no_spread(self, r, n, v, e):
        stocks = numpy.zeros(4)
        for i in range(4):
            stocks[i] = self._volume_polarization_index(r, n, v, e, i)
        return stocks

    # ------------------------------------------------------------------ #
    # brilliance                                                          #
    # ------------------------------------------------------------------ #

    def direction_frequency_brilliance_no_spread(self, r0, n, v, e):
        def func(x):
            return self.direction_frequency_volume_flux_no_spread(r0 + n * x, n, v, e)
        return self.direction_integral_basic(r0, n, func, self.order_number)

    def direction_frequency_brilliance_polarization_no_spread(self, r0, n, v, e):
        stocks = numpy.zeros(4)
        for i in range(4):
            def func(x, i=i):
                return self._volume_polarization_index(r0 + n * x, n, v, e, i)
            stocks[i] = self.direction_integral_basic(r0, n, func, self.order_number)
        return stocks

    # ------------------------------------------------------------------ #
    # ray generation (scalar, faithful)                                   #
    # ------------------------------------------------------------------ #

    def get_ray(self):
        """Return one 18-element ray in SI units (positions in m, col 11 energy
        in J), faithfully matching the Java ``getRay`` for the non-linear model.
        """
        ray = numpy.zeros(self.NUMBER_OF_COLUMNS)
        n = numpy.array([0.0, 0.0, 1.0])
        r = numpy.array([0.0, 0.0, 0.0])
        n0 = numpy.array([0.0, 1.0, 0.0])
        MULT = 2.0
        eb, lp = self.eb, self.lp

        e_max = self.direction_energy(n, n)
        factor = 32 * MULT ** 3 * max(eb.get_x_width(0.0), lp.get_width(0.0)) \
            * max(eb.get_y_width(0.0), lp.get_width(0.0)) \
            * max(eb.length, lp.length) * self.ray_x_angle_range * self.ray_y_angle_range \
            * (self.max_energy - self.min_energy)
        if self.ksi is None:
            prob0 = self.direction_frequency_volume_polarization_no_spread(
                r, n, numpy.array([0.0, 0.0, 1.0]), e_max)[0] / e_max
        else:
            prob0 = self.direction_frequency_volume_flux_no_spread(
                r, n, numpy.array([0.0, 0.0, 1.0]), e_max) / e_max
        if self.e_spread:
            prob0 *= eb.angle_distribution(0, 0)
            factor *= 4 * MULT ** 2 * eb.get_x_spread() * eb.get_y_spread()
        if not (prob0 > 0):
            return ray

        total = 0.0
        lcn = 0
        while True:
            ray[0] = MULT * (2 * self._rng.random() - 1.0) * max(eb.get_x_width(0.0), lp.get_width(0.0))
            ray[2] = MULT * (2 * self._rng.random() - 1.0) * max(eb.get_y_width(0.0), lp.get_width(0.0))
            ray[1] = MULT * (2 * self._rng.random() - 1.0) * max(eb.length, lp.length)
            r[0], r[1], r[2] = ray[0], ray[2], ray[1]
            ray[3] = self.ray_x_angle_range * (2 * self._rng.random() - 1.0)
            ray[5] = self.ray_y_angle_range * (2 * self._rng.random() - 1.0)
            n[0], n[1], n[2] = ray[3], ray[5], 1.0
            n = n / numpy.linalg.norm(n)
            ray[3], ray[5], ray[4] = n[0], n[1], n[2]
            ray[10] = self._rng.random() * (self.max_energy - self.min_energy) + self.min_energy
            if self.e_spread:
                thetax = MULT * eb.get_x_spread() * (2 * self._rng.random() - 1)
                thetay = MULT * eb.get_y_spread() * (2 * self._rng.random() - 1)
                v = numpy.array([thetax, thetay, numpy.sqrt(1 - thetax * thetax - thetay * thetay)])
                if self.ksi is None:
                    pol_param = self.direction_frequency_volume_polarization_no_spread(r, n, v, ray[10])
                else:
                    pol_param = numpy.array([
                        self.direction_frequency_volume_flux_no_spread(r, n, v, ray[10]),
                        self.ksi[0], self.ksi[1], self.ksi[2]])
                prob = pol_param[0] * eb.angle_distribution(thetax, thetay) / ray[10]
            else:
                if self.ksi is None:
                    pol_param = self.direction_frequency_volume_polarization_no_spread(
                        r, n, numpy.array([0.0, 0.0, 1.0]), ray[10])
                else:
                    pol_param = numpy.array([
                        self.direction_frequency_volume_flux_no_spread(
                            r, n, numpy.array([0.0, 0.0, 1.0]), ray[10]),
                        self.ksi[0], self.ksi[1], self.ksi[2]])
                prob = pol_param[0] / ray[10]
            if numpy.isfinite(prob):
                total += prob
            lcn += 1
            if prob / prob0 >= self._rng.random() and numpy.isfinite(prob):
                break

        n = numpy.array([ray[3], ray[4], ray[5]])
        T = self.get_transform(n, n0)
        if self.ksi is not None:
            pol = self.get_polarization(self.ksi)
        else:
            pol = self.get_polarization([pol_param[1] / pol_param[0],
                                         pol_param[2] / pol_param[0],
                                         pol_param[3] / pol_param[0]])
        As = T @ numpy.array([1.0, 0.0, 0.0]) * pol[0]
        ray[6], ray[7], ray[8] = As[0], As[1], As[2]
        As = T @ numpy.array([0.0, 0.0, 1.0]) * pol[1]
        ray[15], ray[16], ray[17] = As[0], As[1], As[2]
        ray[9] = 1.0
        ray[13] = pol[2]
        ray[14] = pol[3]
        self.partial_flux += total * factor
        self.montecarlo_counter += lcn
        return ray

    # ------------------------------------------------------------------ #
    # vectorized helpers                                                  #
    # ------------------------------------------------------------------ #

    def _direction_energy_vec(self, n, v):
        gamma = self.eb.gamma
        inten = self.lp.get_average_intensity()
        mv = numpy.sqrt(1.0 - 1.0 / gamma / gamma)
        pr = numpy.sum(n * v, axis=1)
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        M = inten / self.s_intensity * (1.0 + pr) * (1.0 - mv) / 4.0
        return self.order_number * (1.0 + csphi * mv) * self.lp.photonenergy \
            / (1.0 - pr * mv + M + self.lp.photonenergy / self._MC2_SI / self.eb.gamma * (1.0 + pr))

    def _calculate_gamma_vec(self, n, v, e, inten):
        th2 = (1.0 - numpy.sum(n * v, axis=1)) * 2.0
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        ac = self.lp.photonenergy / self._MC2_SI
        koef = 2.0 * (1.0 + csphi) * self.lp.photonenergy * self.order_number / e - th2
        rho = inten / self.s_intensity / 2.0
        acn = ac / numpy.sqrt(1.0 + rho)
        return numpy.sqrt(1.0 + rho) * (2.0 * acn + numpy.sqrt(4.0 * acn * acn + koef)) / koef

    def _calculate_gamma_derivative_vec(self, n, v, e, inten):
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        ac = self.lp.photonenergy / self._MC2_SI
        rho = inten / self.s_intensity / 2.0
        acn = ac / numpy.sqrt(1.0 + rho)
        gamma = self._calculate_gamma_vec(n, v, e, inten) / numpy.sqrt(1.0 + rho)
        fqratio = e / self.order_number / self.lp.photonenergy
        return fqratio / (1.0 + csphi) / gamma ** 3 * (1.0 + 2.0 * gamma * acn)

    def _get_2d_transform_vec(self, v, n):
        vn = numpy.sum(v * n, axis=1)
        norm = numpy.sqrt((1.0 - vn * vn) * (1.0 - n[:, 0] * n[:, 0]))
        nz = norm != 0.0
        cs = numpy.where(nz, (v[:, 0] - n[:, 0] * vn) / numpy.where(nz, norm, 1.0), 1.0)
        sn = numpy.where(nz, (n[:, 1] * v[:, 2] - n[:, 2] * v[:, 1]) / numpy.where(nz, norm, 1.0), 0.0)
        T = numpy.zeros((v.shape[0], 2, 2))
        T[:, 0, 0] = cs
        T[:, 0, 1] = sn
        T[:, 1, 0] = -sn
        T[:, 1, 1] = cs
        return T

    def _direction_polarization_basic_auxiliary_vec(self, cf1, cf2, intratio, n, B, gamma, v):
        B0 = B[0]
        B1 = B[1]
        gamma2 = gamma * gamma
        mv = numpy.sqrt(1.0 - 1.0 / gamma2)
        pr = numpy.sum(n * v, axis=1)
        sq = numpy.sqrt(1.0 - pr * pr)
        sqrtratio = numpy.sqrt(intratio)
        ex = numpy.broadcast_to(numpy.array([1.0, 0.0, 0.0]), n.shape)
        e0 = _cross(ex, n)
        e0 = e0 / numpy.linalg.norm(e0, axis=1, keepdims=True)
        nv_cross = _cross(n, v)
        nv_norm = numpy.linalg.norm(nv_cross, axis=1)
        use_cross = sq != 0.0
        e1 = numpy.where(use_cross[:, None],
                         nv_cross / numpy.where(nv_norm[:, None] == 0.0, 1.0, nv_norm[:, None]),
                         e0)
        e2 = _cross(n, e1)
        K1 = numpy.dot(B0, B0)
        K2 = numpy.dot(B1, B1)
        a1 = cf1 * (n @ B0)
        a2 = cf1 * (n @ B1)
        a3 = cf2 * (K1 - K2)
        f = fourier_integrator.integrate_vec(self.order_number, a1, a2, a3, _FOURIER_N)
        e1B0 = e1 @ B0
        e1B1 = e1 @ B1
        e2B0 = e2 @ B0
        e2B1 = e2 @ B1
        pol1 = numpy.zeros((n.shape[0], 2))
        pol2 = numpy.zeros((n.shape[0], 2))
        pol1[:, 0] = -e1B0 * f[:, 2] - e1B1 * f[:, 4]
        pol2[:, 0] = -e1B0 * f[:, 3] - e1B1 * f[:, 5]
        pol1[:, 1] = gamma * (mv - intratio * (K1 + K2) / 4.0 / gamma2 / (1.0 + mv)) * sq * f[:, 0] / sqrtratio \
            + (e2B0 * f[:, 2] + e2B1 * f[:, 4]) - sqrtratio * (K1 - K2) / 4.0 / gamma / (1.0 + mv) * f[:, 6] * sq
        pol2[:, 1] = gamma * (mv - intratio * (K1 + K2) / 4.0 / gamma2 / (1.0 + mv)) * sq * f[:, 1] / sqrtratio \
            + (e2B0 * f[:, 3] + e2B1 * f[:, 5]) - sqrtratio * (K1 - K2) / 4.0 / gamma / (1.0 + mv) * f[:, 7] * sq
        T = self._get_2d_transform_vec(v, n)
        pol1t = numpy.einsum('bij,bj->bi', T.transpose(0, 2, 1), pol1)
        pol2t = numpy.einsum('bij,bj->bi', T.transpose(0, 2, 1), pol2)
        res = numpy.zeros((n.shape[0], 4))
        res[:, 0] = (pol1t[:, 0] ** 2 + pol2t[:, 0] ** 2 + pol1t[:, 1] ** 2 + pol2t[:, 1] ** 2) / 2.0
        res[:, 1] = pol1t[:, 0] * pol1t[:, 1] + pol2t[:, 0] * pol2t[:, 1]
        res[:, 2] = pol2t[:, 0] * pol1t[:, 1] - pol1t[:, 0] * pol2t[:, 1]
        res[:, 3] = (pol1t[:, 0] ** 2 + pol2t[:, 0] ** 2 - pol1t[:, 1] ** 2 - pol2t[:, 1] ** 2) / 2.0
        bad = ~numpy.isfinite(res).all(axis=1) | (res[:, 0] == 0.0)
        res[bad, :] = 0.0
        return res

    def _direction_polarization_basic_vec(self, n, v, e, gamma, inten):
        B = n.shape[0]
        out = numpy.zeros((B, 4))
        valid = gamma >= 1.0
        if not valid.any():
            return out
        nv = n[valid]
        vv = v[valid]
        ev = e[valid]
        gv = gamma[valid]
        iv = inten[valid]
        gamma2 = gv * gv
        mv = numpy.sqrt(1.0 - 1.0 / gamma2)
        pr = numpy.sum(nv * vv, axis=1)
        intratio = iv / self.s_intensity
        M = intratio * (1.0 + pr) / 4.0 * (1.0 - mv)
        coef1 = ev / self.lp.photonenergy * numpy.sqrt(intratio) / (1.0 + mv) / gv
        coef2 = ev / self.lp.photonenergy * intratio * (1.0 + pr) / (gv * (1.0 + mv)) ** 2 / 8.0
        coef3 = self.total_flux * self.order_number * 3.0 / 2.0 / numpy.pi \
            / ((1.0 - pr * mv) * (1.0 + M)) ** 2 / gamma2
        Br = self._polarization_branch()
        if Br is not None:
            aux = self._direction_polarization_basic_auxiliary_vec(coef1, coef2, intratio, nv, Br, gv, vv)
        else:
            # Phase-averaging case: fall back to scalar (rare).
            aux = numpy.array([self.direction_polarization_basic(nv[i], vv[i], ev[i], gv[i], iv[i])
                               for i in range(nv.shape[0])])
        out[valid] = aux * coef3[:, None]
        return out

    def _direction_frequency_polarization_no_spread_vec(self, n, v, r, e):
        """Vectorized index-path spectral polarization (returns 0 off-resonance)."""
        inten = self.lp.get_intensity(r)
        gamma = self._calculate_gamma_vec(n, v, e, inten)
        factor = self.eb.gamma_distribution(gamma) / self._calculate_gamma_derivative_vec(n, v, e, inten)
        res = self._direction_polarization_basic_vec(n, v, e, gamma, inten) * factor[:, None]
        bad = numpy.isnan(gamma) | (gamma <= 0.0)
        res[bad, :] = 0.0
        res = numpy.where(numpy.isfinite(res), res, 0.0)
        return res

    def _volume_polarization_vec(self, r, n, v, e):
        """Vectorized ``direction_frequency_volume_polarization_no_spread`` using a
        fixed Gauss-Legendre quadrature for the time integral."""
        B = r.shape[0]
        eb, lp = self.eb, self.lp
        rph = lp.get_transformed_coordinates_vec(r)
        semilength = self.INT_RANGE * eb.length * lp.length \
            / numpy.sqrt(eb.length ** 2 + lp.length ** 2)
        shft = ((rph[:, 2] - lp.delay) * eb.length ** 2
                + (r[:, 2] - eb.shift[2]) * lp.length ** 2) / (eb.length ** 2 + lp.length ** 2)
        zmin = -semilength + shft
        zmax = semilength + shft
        nt = _GL_TIME_X.shape[0]
        xs = zmin[:, None] + (zmax - zmin)[:, None] * 0.5 * (_GL_TIME_X[None, :] + 1.0)
        ws = 0.5 * (zmax - zmin)[:, None] * _GL_TIME_W[None, :]
        bn = B * nt
        n_rep = numpy.repeat(n, nt, axis=0)
        v_rep = numpy.repeat(v, nt, axis=0)
        e_rep = numpy.repeat(e, nt, axis=0)
        rphh_rep = numpy.empty((bn, 3))
        rphh_rep[:, 0] = numpy.repeat(rph[:, 0], nt)
        rphh_rep[:, 1] = numpy.repeat(rph[:, 1], nt)
        rphh_rep[:, 2] = (rph[:, 2, None] - xs).reshape(bn)
        pol = self._direction_frequency_polarization_no_spread_vec(n_rep, v_rep, rphh_rep, e_rep)
        pol = pol.reshape(B, nt, 4)
        ree_rep = numpy.empty((bn, 3))
        ree_rep[:, 0] = numpy.repeat(r[:, 0], nt)
        ree_rep[:, 1] = numpy.repeat(r[:, 1], nt)
        ree_rep[:, 2] = (r[:, 2, None] - xs).reshape(bn)
        eb_l = eb.l_spatial_distribution(ree_rep).reshape(B, nt)
        lp_l = lp.l_spatial_distribution(rphh_rep).reshape(B, nt)
        integrand = pol * (eb_l * lp_l)[:, :, None]
        integral = numpy.sum(integrand * ws[:, :, None], axis=1)
        pref = 2.0 * numpy.pi * numpy.sqrt((lp.get_width2(0.0) + eb.get_x_width2(0.0))
                                           * (lp.get_width2(0.0) + eb.get_y_width2(0.0)))
        return pref * integral * lp.t_spatial_distribution(rph)[:, None] \
            * eb.t_spatial_distribution(r)[:, None]

    # ------------------------------------------------------------------ #
    # vectorized bulk ray generation                                      #
    # ------------------------------------------------------------------ #

    def get_rays(self, nrays):
        """Return an ``(nrays, 18)`` array of rays in SI units.

        A vectorized importance-sampled rejection sampler with the same
        statistical distribution as :meth:`get_ray`, using a fixed Gauss-Legendre
        quadrature for the longitudinal time integral and a fixed-node vectorized
        Fourier integrator for the harmonics.
        """
        nrays = int(nrays)
        out = numpy.zeros((nrays, self.NUMBER_OF_COLUMNS))
        if nrays <= 0:
            return out
        if self.ksi is not None:
            for i in range(nrays):
                out[i] = self.get_ray()
            return out

        MULT = 2.0
        eb, lp = self.eb, self.lp
        n0 = numpy.array([0.0, 1.0, 0.0])
        n_axis = numpy.array([0.0, 0.0, 1.0])
        v_axis = numpy.array([0.0, 0.0, 1.0])

        e_max = self.direction_energy(n_axis, n_axis)
        factor = 32 * MULT ** 3 * max(eb.get_x_width(0.0), lp.get_width(0.0)) \
            * max(eb.get_y_width(0.0), lp.get_width(0.0)) \
            * max(eb.length, lp.length) * self.ray_x_angle_range * self.ray_y_angle_range \
            * (self.max_energy - self.min_energy)
        prob0 = self.direction_frequency_volume_polarization_no_spread(
            numpy.zeros(3), n_axis, v_axis, e_max)[0] / e_max
        if self.e_spread:
            prob0 *= eb.angle_distribution(0.0, 0.0)
            factor *= 4 * MULT ** 2 * eb.get_x_spread() * eb.get_y_spread()
        if not (prob0 > 0):
            return out

        mu, A = self._volume_flux_gaussian_params()
        Sigma = numpy.linalg.inv(A) / 2.0
        L = numpy.linalg.cholesky(Sigma)
        SAFETY = 5.0
        rng = self._rng

        total_sum = 0.0
        total_iter = 0
        filled = 0
        MAX_BATCH = 2000
        while filled < nrays:
            batch = min(nrays, MAX_BATCH)
            r = mu + rng.standard_normal((batch, 3)) @ L.T
            x, y, z = r[:, 0], r[:, 1], r[:, 2]
            ax = self.ray_x_angle_range * (2 * rng.random(batch) - 1)
            ay = self.ray_y_angle_range * (2 * rng.random(batch) - 1)
            n_phys = numpy.stack([ax, ay, numpy.ones(batch)], axis=1)
            n_phys /= numpy.linalg.norm(n_phys, axis=1, keepdims=True)

            if self.e_spread:
                thetax = MULT * eb.get_x_spread() * (2 * rng.random(batch) - 1)
                thetay = MULT * eb.get_y_spread() * (2 * rng.random(batch) - 1)
                v = numpy.stack([thetax, thetay, numpy.sqrt(1 - thetax ** 2 - thetay ** 2)], axis=1)
            else:
                thetax = numpy.zeros(batch)
                thetay = numpy.zeros(batch)
                v = numpy.tile(v_axis, (batch, 1))

            e_peak = self._direction_energy_vec(n_phys, v)
            sigma_E = 2.0 * eb.delgamma * e_peak
            en = e_peak + sigma_E * rng.standard_normal(batch)

            stocks = self._volume_polarization_vec(r, n_phys, v, en)
            pol0 = stocks[:, 0]
            if self.e_spread:
                prob = pol0 * eb.angle_distribution(thetax, thetay) / en
            else:
                prob = pol0 / en

            dr = r - mu
            corr_r = numpy.exp(numpy.minimum(numpy.sum((dr @ A) * dr, axis=1), 700.0))
            corr_E = (e_peak / e_max) * numpy.exp(
                numpy.minimum((en - e_peak) ** 2 / (2.0 * sigma_E ** 2), 700.0))

            in_range = (en >= self.min_energy) & (en <= self.max_energy)
            finite = numpy.isfinite(prob) & in_range & numpy.all(numpy.isfinite(r), axis=1)
            total_sum += float((prob * corr_r * corr_E)[finite].sum())
            total_iter += batch
            ratio = (prob / prob0) * corr_r * corr_E / SAFETY
            accept = finite & (ratio >= rng.random(batch))
            inds = numpy.nonzero(accept)[0]
            take = inds[:nrays - filled]

            if len(take) > 0:
                xk, yk, zk = x[take], y[take], z[take]
                nk = n_phys[take]
                ek = en[take]
                stocksk = stocks[take]
                pol0k = stocksk[:, 0]
                ksi = stocksk[:, 1:] / pol0k[:, None]

                pol = self._get_polarization_vec(ksi)
                n_new = numpy.stack([nk[:, 0], nk[:, 2], nk[:, 1]], axis=1)
                T = self._get_transform_vec(n_new, n0)
                Es = (T @ numpy.array([1.0, 0.0, 0.0])) * pol[:, 0][:, None]
                Ep = (T @ numpy.array([0.0, 0.0, 1.0])) * pol[:, 1][:, None]

                idx = numpy.arange(filled, filled + len(take))
                out[idx, 0] = xk
                out[idx, 1] = zk
                out[idx, 2] = yk
                out[idx, 3] = nk[:, 0]
                out[idx, 4] = nk[:, 2]
                out[idx, 5] = nk[:, 1]
                out[idx, 6] = Es[:, 0]
                out[idx, 7] = Es[:, 1]
                out[idx, 8] = Es[:, 2]
                out[idx, 9] = 1.0
                out[idx, 10] = ek
                out[idx, 13] = pol[:, 2]
                out[idx, 14] = pol[:, 3]
                out[idx, 15] = Ep[:, 0]
                out[idx, 16] = Ep[:, 1]
                out[idx, 17] = Ep[:, 2]
                filled += len(take)

        self.partial_flux += total_sum * factor
        self.montecarlo_counter += total_iter
        return out
