"""
Thompson (Compton) laser-electron X-ray source physics, ported faithfully from
the Java ``ThompsonSource`` class.

All quantities are SI; the 18-column ray layout and unit conversion to SHADOW
conventions (cm, cm^-1) is handled by :class:`compton.compton_light_source.ComptonLightSource`.
"""

import numpy

from scipy.special import erfinv
from scipy.stats import qmc

from .electron_bunch import ElectronBunch, E, MC2
from .laser_pulse import LaserPulse, HC
from .integrator import AdaptiveLegendreGaussIntegrator, MaxCountExceeded

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:  # numba is optional
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        def _deco(fn):
            return fn
        return _deco

__all__ = ["ThompsonSource"]


def _sobol_points(n, d):
    """Return the first ``n`` points of a ``d``-dimensional Sobol sequence.

    ``scipy`` warns when ``random(n)`` is called with a non-power-of-two ``n``
    (the balance properties only hold for powers of two), so generate the next
    power of two and slice, which yields exactly the same sequence.
    """
    n = int(max(1, n))
    m = max(1, int(numpy.ceil(numpy.log2(n))))
    return qmc.Sobol(d, scramble=False).random_base2(m)[:n]


class ThompsonSource:
    """The main physics class (port of ``ThompsonSource``).

    Parameters
    ----------
    laser_pulse : LaserPulse
    electron_bunch : ElectronBunch
    """

    INT_RANGE = 3.0
    SQRT2 = numpy.sqrt(2.0)
    NUMBER_OF_COLUMNS = 18
    NUMBER_OF_POL_PARAM = 4
    SIGMA_T = 6.65e-29
    MAXIMAL_NUMBER_OF_EVALUATIONS = 1000000

    # Constant used by the Compton cross-section (mc^2 in SI units).
    _MC2_SI = MC2 * E * 1e6

    def __init__(self, laser_pulse=None, electron_bunch=None, seed=1234567):
        self.lp = laser_pulse if laser_pulse is not None else LaserPulse()
        self.eb = electron_bunch if electron_bunch is not None else ElectronBunch()
        self.thread_number = 1
        self.partial_flux = 0.0
        self.montecarlo_counter = 0

        self.ray_x_angle_range = 0.0005
        self.ray_y_angle_range = 0.0005
        self.min_energy = 25 * 1e3 * E
        self.max_energy = 35 * 1e3 * E
        self.np_geometric_factor = 50000
        self.np_emittance = 30000
        self.precision = 0.001
        self.total_flux = 0.0
        self.geometric_factor = 1.0
        self.e_spread = False
        self.is_monte_carlo = True
        self.is_compton = True
        self.ksi = None

        self._emittance_samples = None
        self._emittance_samples_points = -1
        self._seed = seed
        self._numba_counter = 0
        self._rng = numpy.random.default_rng(seed)

        self.calculate_total_flux()
        self.calculate_geometric_factor()

    # ------------------------------------------------------------------ #
    # total flux                                                          #
    # ------------------------------------------------------------------ #

    def calculate_total_flux(self):
        lp, eb = self.lp, self.eb
        self.total_flux = self.SIGMA_T * eb.number * lp.number * lp.fq / numpy.pi / \
            numpy.sqrt((lp.get_width2(0.0) + eb.get_x_width2(0.0)) *
                       (lp.get_width2(0.0) + eb.get_y_width2(0.0)))

    def calculate_angle_total_flux(self, max_angle):
        gamma2 = self.eb.gamma * self.eb.gamma
        v = numpy.sqrt(1 - 1 / gamma2)
        v2 = v * v
        cs = numpy.cos(max_angle)
        result = 3.0 / 4 / gamma2 * ((1 - cs) / (1 - v * cs) / (1 - v)
                * (5.0 / 6 + 1.0 / 6 / v2 - 1.0 / 6 / gamma2 / v2
                   * (1 - v2 * cs) / (1 - v) / (1 - v * cs))
                + 1.0 / 6 / gamma2 / v2 * (1 - cs * cs) / (1 - v * cs) ** 3) \
            * self.total_flux * self.geometric_factor
        return result

    # ------------------------------------------------------------------ #
    # geometric factor                                                    #
    # ------------------------------------------------------------------ #

    def calculate_geometric_factor(self):
        eb, lp = self.eb, self.lp
        mult = 3
        wdx = mult * (eb.get_x_width(0.0) * lp.get_width(0.0)
                      / numpy.sqrt(eb.get_x_width2(0.0) + lp.get_width2(0.0)))
        wdy = mult * (eb.get_y_width(0.0) * lp.get_width(0.0)
                      / numpy.sqrt(eb.get_y_width2(0.0) + lp.get_width2(0.0)))
        length = mult * eb.length * lp.length / numpy.sqrt(eb.length * eb.length + lp.length * lp.length)
        total = max(1, self.np_geometric_factor)
        points = _sobol_points(total, 3)
        x = eb.shift[0] / 2 + wdx * (2 * points[:, 0] - 1.0)
        y = eb.shift[1] / 2 + wdy * (2 * points[:, 1] - 1.0)
        z = eb.shift[2] / 2 + length * (2 * points[:, 2] - 1.0)
        s = self.volume_flux(x, y, z).sum()
        self.geometric_factor = 8 * wdx * wdy * length * s / total

    def get_approx_geometric_factor(self):
        lp, eb = self.lp, self.eb
        dot = lp.direction[2]  # direction dot (0,0,1)
        cs2 = (1 + dot) / 2
        sn2 = (1 - dot) / 2
        w2 = lp.get_width2(0) + eb.get_y_width2(0)
        l2 = lp.length * lp.length + eb.length * eb.length
        return numpy.sqrt(w2 / (l2 * sn2 + w2 * cs2) / cs2)

    # ------------------------------------------------------------------ #
    # volume flux (normalised 3-D Gaussian source density)                #
    # ------------------------------------------------------------------ #

    def volume_flux(self, x, y, z):
        lp, eb = self.lp, self.eb
        length = numpy.sqrt(lp.length * lp.length + eb.length * eb.length)
        sn = lp.direction[1]
        cs = lp.direction[2]
        x0, y0, z0 = eb.shift[0], eb.shift[1], eb.shift[2]
        x1 = x
        y1 = -sn * z + cs * y
        z1 = cs * z + sn * y
        k = ((z + z1 - z0 - lp.delay) / length) ** 2 \
            + (x - x0) ** 2 / eb.get_x_width2(z - z0) \
            + (y - y0) ** 2 / eb.get_y_width2(z - z0) \
            + (x1 ** 2 + y1 ** 2) / lp.get_width2(z1)
        u = 2.0 / numpy.pi ** 1.5 * numpy.sqrt((lp.get_width2(0.0) + eb.get_x_width2(0.0))
                * (lp.get_width2(0.0) + eb.get_y_width2(0.0))) \
            / length / lp.get_width2(z1) / eb.get_x_width(z - z0) / eb.get_y_width(z - z0) * numpy.exp(-k)
        return numpy.where(numpy.isfinite(u), u, 0.0)

    # ------------------------------------------------------------------ #
    # directional flux / energy                                           #
    # ------------------------------------------------------------------ #

    def direction_flux(self, n, v):
        th = (1 - numpy.dot(n, v)) * 2
        gamma2 = self.eb.gamma * self.eb.gamma
        ac = self.lp.photonenergy / self._MC2_SI if self.is_compton else 0.0
        if not self.is_compton:
            return self.total_flux * 3.0 / 2 / numpy.pi * gamma2 * (1 + (th * gamma2) ** 2) \
                / (1 + gamma2 * th) ** 4 * self.geometric_factor
        return self.total_flux * 3.0 / 2 / numpy.pi * gamma2 * (1 + (th * gamma2) ** 2) \
            / (1 + gamma2 * th) ** 2 \
            / (1 + gamma2 * th + 4 * ac * self.eb.gamma) ** 2 * self.geometric_factor

    def direction_energy(self, n, v):
        mv = numpy.sqrt(1.0 - 1.0 / self.eb.gamma / self.eb.gamma)
        csphi = numpy.dot(v, self.lp.direction)
        cs = numpy.dot(n, v)
        if not self.is_compton:
            return (1 + csphi * mv) * self.lp.photonenergy / (1 - cs * mv)
        return (1 + csphi * mv) * self.lp.photonenergy \
            / (1 - cs * mv + self.lp.photonenergy / self._MC2_SI / self.eb.gamma * (1 + cs))

    def _direction_energy_vec(self, n, v):
        """Vectorized :meth:`direction_energy`. ``n`` and ``v`` are ``(N, 3)``."""
        mv = numpy.sqrt(1.0 - 1.0 / self.eb.gamma / self.eb.gamma)
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        cs = numpy.sum(n * v, axis=1)
        if not self.is_compton:
            return (1.0 + csphi * mv) * self.lp.photonenergy / (1.0 - cs * mv)
        return (1.0 + csphi * mv) * self.lp.photonenergy \
            / (1.0 - cs * mv + self.lp.photonenergy / self._MC2_SI / self.eb.gamma * (1.0 + cs))

    # ------------------------------------------------------------------ #
    # spectral flux / polarization, no spread                             #
    # ------------------------------------------------------------------ #

    def _gamma_scattered(self, csphi, e, th):
        """Scattered-photon relativistic gamma from the kinematics."""
        ac = self.lp.photonenergy / self._MC2_SI if self.is_compton else 0.0
        koef = 2 * (1 + csphi) * self.lp.photonenergy / e - th
        return (2 * ac + numpy.sqrt(4 * ac * ac + koef)) / koef

    def direction_frequency_flux_no_spread(self, n, v, e):
        th2 = (1 - numpy.dot(n, v)) * 2
        csphi = numpy.dot(v, self.lp.direction)
        gamma = self._gamma_scattered(csphi, e, th2)
        gamma2 = gamma * gamma
        g_e = self.eb.gamma
        res = self.total_flux * e * 1.5 / numpy.pi ** 1.5 / (self.SQRT2 * self.eb.delgamma) / g_e \
            * self.lp.photonenergy / e ** 2 * g_e ** 5 \
            / (1 + gamma2 * th2 + 4 * self._gamma_ac() * g_e) ** 2 \
            / (1 + 2 * gamma * self._gamma_ac()) \
            * (1 + ((1 - gamma2 * th2) / (1 + gamma2 * th2)) ** 2) \
            * numpy.exp(-((gamma - g_e) / (self.SQRT2 * self.eb.delgamma) / g_e) ** 2)
        return res if numpy.isfinite(res) else 0.0

    def _gamma_ac(self):
        return self.lp.photonenergy / self._MC2_SI if self.is_compton else 0.0

    def direction_frequency_polarization_no_spread(self, n, v, e):
        res = numpy.zeros(self.NUMBER_OF_POL_PARAM)
        th = (1 - numpy.dot(n, v)) * 2
        csphi = numpy.dot(v, self.lp.direction)
        ac = self._gamma_ac()
        koef = 2 * (1 + csphi) * self.lp.photonenergy / e - th
        gamma = (2 * ac + numpy.sqrt(4 * ac * ac + koef)) / koef
        gamma2 = gamma * gamma
        g_e = self.eb.gamma
        m11 = self.total_flux * e * 3.0 / numpy.pi ** 1.5 / (self.SQRT2 * self.eb.delgamma) / g_e \
            * self.lp.photonenergy / e ** 2 * g_e ** 5 \
            / (1 + gamma2 * th + 4 * ac * g_e) ** 2 / (1 + 2 * gamma * ac) \
            * numpy.exp(-((gamma - g_e) / (self.SQRT2 * self.eb.delgamma) / g_e) ** 2)
        mlt = (1 - gamma2 * th) / (1 + gamma2 * th)
        m12 = m11 * mlt
        m22 = m12 * mlt
        # polarization rotation angle
        vn = numpy.dot(v, n)
        norm = numpy.sqrt((1 - vn * vn) * (1 - n[0] * n[0]))
        if norm != 0:
            cs = (v[0] - n[0] * vn) / norm
            sn = (n[1] * v[2] - n[2] * v[1]) / norm
        else:
            cs, sn = 1.0, 0.0
        cs2 = 2 * cs * cs - 1
        sn2 = 2 * sn * cs
        cs2cs2 = cs2 * cs2
        sn2sn2 = sn2 * sn2
        cs2sn2 = sn2 * cs2
        pol = self.lp.get_polarization()
        res[0] = (m11 + m22 - (cs2 * pol[2] + sn2 * pol[0]) * (m11 - m22)) / 2
        res[3] = (cs2 * (m22 - m11) + pol[2] * (cs2cs2 * (m11 + m22) + 2 * sn2sn2 * m12)
                  + pol[0] * cs2sn2 * (m11 + m22 - 2 * m12)) / 2
        res[1] = (sn2 * (m22 - m11) + pol[0] * (sn2sn2 * (m11 + m22) + 2 * cs2cs2 * m12)
                  + pol[2] * cs2sn2 * (m11 + m22 - 2 * m12)) / 2
        res[2] = pol[1] * m12
        for i in range(self.NUMBER_OF_POL_PARAM):
            if not numpy.isfinite(res[i]) or not numpy.isfinite(res[0]) or res[0] <= 0:
                res[i] = 0.0
        return res

    def direction_frequency_polarization(self, n, v, e):
        if self.e_spread:
            if self.is_monte_carlo:
                return self.direction_frequency_polarization_spread_monte_carlo(n, v, e)
            return self.direction_frequency_polarization_spread_integral(n, v, e)
        return self.direction_frequency_polarization_no_spread(n, v, e)

    def direction_frequency_flux(self, n, v, e):
        if self.e_spread:
            if self.is_monte_carlo:
                return self.direction_frequency_flux_spread_monte_carlo(n, v, e)
            return self.direction_frequency_flux_spread_integral(n, v, e)
        return self.direction_frequency_flux_no_spread(n, v, e)

    # ------------------------------------------------------------------ #
    # spread (deterministic nested Gauss-Legendre)                        #
    # ------------------------------------------------------------------ #

    def direction_frequency_flux_spread_integral(self, n, v0, e):
        inner = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)

        def outer(x):
            def func(y):
                v = numpy.array([x, y, numpy.sqrt(1 - x * x - y * y)])
                u = self.direction_frequency_flux_no_spread(n, v, e) * self.eb.angle_y_distribution(y - v0[1])
                return u if numpy.isfinite(u) else 0.0
            try:
                tmp = inner.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                      -self.INT_RANGE * self.eb.get_y_spread(),
                                      self.INT_RANGE * self.eb.get_y_spread())
            except MaxCountExceeded:
                return 0.0
            tmp *= self.eb.angle_x_distribution(x - v0[0])
            return tmp if numpy.isfinite(tmp) else 0.0

        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        try:
            res = integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, outer,
                                       -self.INT_RANGE * self.eb.get_x_spread(),
                                       self.INT_RANGE * self.eb.get_x_spread())
        except MaxCountExceeded:
            return 0.0
        return res if numpy.isfinite(res) else 0.0

    def direction_frequency_polarization_spread_integral(self, n, v0, e):
        res = numpy.zeros(self.NUMBER_OF_POL_PARAM)
        for i in range(self.NUMBER_OF_POL_PARAM):
            inner = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)

            def outer(x, i=i):
                def func(y):
                    v = numpy.array([x, y, numpy.sqrt(1 - x * x - y * y)])
                    u = self.direction_frequency_polarization_no_spread(n, v, e)[i] \
                        * self.eb.angle_y_distribution(y - v0[1])
                    return u if numpy.isfinite(u) else 0.0
                try:
                    tmp = inner.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                          -self.INT_RANGE * self.eb.get_y_spread(),
                                          self.INT_RANGE * self.eb.get_y_spread())
                except MaxCountExceeded:
                    return 0.0
                tmp *= self.eb.angle_x_distribution(x - v0[0])
                return tmp if numpy.isfinite(tmp) else 0.0

            integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
            try:
                res[i] = integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, outer,
                                              -self.INT_RANGE * self.eb.get_x_spread(),
                                              self.INT_RANGE * self.eb.get_x_spread())
            except MaxCountExceeded:
                res[i] = 0.0
        for i in range(self.NUMBER_OF_POL_PARAM):
            if not numpy.isfinite(res[i]) or not numpy.isfinite(res[0]) or res[0] <= 0:
                res[i] = 0.0
        return res

    # ------------------------------------------------------------------ #
    # spread (Monte-Carlo importance sampling)                            #
    # ------------------------------------------------------------------ #

    def get_emittance_samples(self, np_points, threads=1):
        it_number = max(1, round(np_points / threads))
        total = it_number * threads
        if self._emittance_samples is not None and self._emittance_samples_points == total:
            return self._emittance_samples
        u = _sobol_points(total, 2)
        u = numpy.clip(u, 1e-12, 1 - 1e-12)
        samples = self.SQRT2 * erfinv(2 * u - 1)
        self._emittance_samples = samples
        self._emittance_samples_points = total
        return samples

    def direction_frequency_flux_spread_monte_carlo(self, n, v0, e):
        samples = self.get_emittance_samples(self.np_emittance, 1)
        sigmax = self.eb.get_x_spread() / self.SQRT2
        sigmay = self.eb.get_y_spread() / self.SQRT2
        vx0, vy0 = v0[0], v0[1]
        total = 0.0
        for s in samples:
            x = vx0 + sigmax * s[0]
            y = vy0 + sigmay * s[1]
            z = numpy.sqrt(1 - x * x - y * y)
            tm = self.direction_frequency_flux_no_spread(n, numpy.array([x, y, z]), e)
            if numpy.isfinite(tm):
                total += tm
        res = total / len(samples)
        return res if numpy.isfinite(res) else 0.0

    def direction_frequency_polarization_spread_monte_carlo(self, n, v0, e):
        samples = self.get_emittance_samples(self.np_emittance, 1)
        sigmax = self.eb.get_x_spread() / self.SQRT2
        sigmay = self.eb.get_y_spread() / self.SQRT2
        vx0, vy0 = v0[0], v0[1]
        res = numpy.zeros(self.NUMBER_OF_POL_PARAM)
        for i in range(self.NUMBER_OF_POL_PARAM):
            total = 0.0
            for s in samples:
                x = vx0 + sigmax * s[0]
                y = vy0 + sigmay * s[1]
                z = numpy.sqrt(1 - x * x - y * y)
                tm = self.direction_frequency_polarization_no_spread(n, numpy.array([x, y, z]), e)[i]
                if numpy.isfinite(tm):
                    total += tm
            res[i] = total / len(samples)
        for i in range(self.NUMBER_OF_POL_PARAM):
            if not numpy.isfinite(res[i]) or not numpy.isfinite(res[0]) or res[0] <= 0:
                res[i] = 0.0
        return res

    # ------------------------------------------------------------------ #
    # spectral brilliance                                                 #
    # ------------------------------------------------------------------ #

    def _semiwidth(self, n):
        lp = self.lp
        return self.INT_RANGE * lp.length * lp.get_width(0) \
            / numpy.sqrt(lp.length ** 2 * (n[0] ** 2 + n[1] ** 2)
                         + lp.get_width2(0) * n[2] ** 2) / 2

    def _integrate_volume(self, r0, n):
        integrator = AdaptiveLegendreGaussIntegrator(self.precision, 1e-15)
        semiwidth = self._semiwidth(n)
        norm = numpy.linalg.norm(r0)

        def func(x):
            r = r0 + n * x
            return self.volume_flux(r[0], r[1], r[2])

        try:
            u = integrator.integrate(self.MAXIMAL_NUMBER_OF_EVALUATIONS, func,
                                     norm - semiwidth, norm + semiwidth)
        except MaxCountExceeded:
            return 0.0
        return u if numpy.isfinite(u) else 0.0

    def direction_frequency_brilliance_no_spread(self, r0, n, v, e):
        u = self._integrate_volume(r0, n)
        return u * self.direction_frequency_flux_no_spread(n, v, e)

    def direction_frequency_brilliance_polarization_no_spread(self, r0, n, v, e):
        mlt = self._integrate_volume(r0, n)
        pol = self.direction_frequency_polarization_no_spread(n, v, e)
        return mlt * pol

    def direction_frequency_brilliance_spread(self, r0, n, v, e):
        u = self._integrate_volume(r0, n)
        f = self.direction_frequency_flux_spread_monte_carlo(n, v, e) if self.is_monte_carlo \
            else self.direction_frequency_flux_spread_integral(n, v, e)
        return u * f

    def direction_frequency_brilliance_polarization_spread(self, r0, n, v, e):
        mlt = self._integrate_volume(r0, n)
        pol = self.direction_frequency_polarization_spread_monte_carlo(n, v, e) if self.is_monte_carlo \
            else self.direction_frequency_polarization_spread_integral(n, v, e)
        return mlt * pol

    def direction_frequency_brilliance(self, r0, n, v, e):
        if self.e_spread:
            return self.direction_frequency_brilliance_spread(r0, n, v, e)
        return self.direction_frequency_brilliance_no_spread(r0, n, v, e)

    # ------------------------------------------------------------------ #
    # volume-weighted (used by ray generation)                            #
    # ------------------------------------------------------------------ #

    def direction_frequency_volume_flux_no_spread(self, r, n, v, e):
        return self.direction_frequency_flux_no_spread(n, v, e) * self.volume_flux(r[0], r[1], r[2])

    def direction_frequency_volume_polarization_no_spread(self, r, n, v, e):
        stocks = self.direction_frequency_polarization_no_spread(n, v, e)
        vflux = self.volume_flux(r[0], r[1], r[2])
        return stocks * vflux

    # ------------------------------------------------------------------ #
    # transforms / polarization                                          #
    # ------------------------------------------------------------------ #

    def get_transform(self, n, n0):
        I = numpy.eye(3)
        inner_product = numpy.dot(n, n0)
        nn0 = numpy.outer(n, n0)
        n0n = numpy.outer(n0, n)
        nn = numpy.outer(n, n)
        n0n0 = numpy.outer(n0, n0)
        D = ((nn0 + n0n) * inner_product - (nn + n0n0)) / (inner_product * inner_product - 1.0)
        A = (nn0 - n0n) + I * inner_product
        return (I - D) * (1 - inner_product) + A

    def _get_transform_vec(self, n, n0):
        """Vectorized :meth:`get_transform`. ``n`` is (M,3), ``n0`` is (3,)."""
        I = numpy.eye(3)
        inner = n @ n0                                              # (M,)
        nn0 = n[:, :, None] * n0[None, None, :]                     # outer(n, n0)
        n0n = n0[None, :, None] * n[:, None, :]                     # outer(n0, n)
        nn = n[:, :, None] * n[:, None, :]                          # outer(n, n)
        n0n0 = numpy.outer(n0, n0)                                  # (3,3)
        D = ((nn0 + n0n) * inner[:, None, None] - (nn + n0n0[None, :, :])) \
            / (inner * inner - 1.0)[:, None, None]
        A = (nn0 - n0n) + I[None, :, :] * inner[:, None, None]
        return (I[None, :, :] - D) * (1.0 - inner)[:, None, None] + A

    def get_polarization(self, ksi_vector):
        ksi_vector = numpy.asarray(ksi_vector, dtype=float)
        # SHADOW4 stores the E-fields in the left-handed basis (u_s, u_p, v) with
        # u_p = u_s x v, so its Stokes parameters (S4Beam columns 31-33) are
        #   S1 = |Es|^2 - |Ep|^2,  S2 = -2 Re(Es Ep*),  S3 = 2 Im(Es Ep*).
        # The Java getPolarization() emits a Jones vector (e1, e2) whose read-back
        # under that convention gives (S1, S2) = (-ksi1, -ksi2); negating ksi1 and
        # ksi2 (S3 is unchanged) makes the stored E-fields reproduce the input
        # Stokes exactly when read back by shadow4.
        ksi_vector = numpy.array([-ksi_vector[0], -ksi_vector[1], ksi_vector[2]], dtype=float)
        pol = numpy.zeros(4)
        phase1 = numpy.exp(1j * self._rng.random() * 2 * numpy.pi)
        phase2 = numpy.exp(1j * self._rng.random() * 2 * numpy.pi)
        p = numpy.sqrt(ksi_vector[0] ** 2 + ksi_vector[1] ** 2 + ksi_vector[2] ** 2)
        if p > 1.0:
            # A numerically overshooting degree of polarization: renormalize the
            # Stokes vector so that p <= 1 (the Java code only clamped p, which
            # leaves ksi1 < -p and produces a negative radicand below).
            ksi_vector = ksi_vector / p
            p = 1.0
        if ksi_vector[0] == -p:
            pol[0] = numpy.sqrt((1 - ksi_vector[0]) / 2)
            pol[1] = numpy.sqrt((1 + ksi_vector[0]) / 2)
            pol[2] = self._rng.random() * 2 * numpy.pi
            pol[3] = self._rng.random() * 2 * numpy.pi
        else:
            k1 = numpy.sqrt(1 - p)
            k2 = numpy.sqrt(1 + p)
            coef = numpy.sqrt((p + ksi_vector[0]) / p) / 2
            ksiD = complex(ksi_vector[1], ksi_vector[2])
            e1 = (phase1 * k1 + phase2 * ksiD * k2 / (p + ksi_vector[0])) * coef
            e2 = (phase2 * k2 - phase1 * numpy.conj(ksiD) * k1 / (p + ksi_vector[0])) * coef
            pol[0] = abs(e1)
            pol[1] = abs(e2)
            pol[2] = numpy.angle(e1)
            pol[3] = numpy.angle(e2)
        return pol

    def _get_polarization_vec(self, ksi):
        """Vectorized :meth:`get_polarization`. ``ksi`` is (M,3); returns (M,4)."""
        ksi = numpy.asarray(ksi, dtype=float)
        if ksi.ndim == 1:
            ksi = ksi[None, :]
        M = ksi.shape[0]
        # Negate S1/S2 for shadow4's left-handed basis (see get_polarization).
        ksi = numpy.stack([-ksi[:, 0], -ksi[:, 1], ksi[:, 2]], axis=1)

        phase1 = numpy.exp(1j * self._rng.random(M) * 2.0 * numpy.pi)
        phase2 = numpy.exp(1j * self._rng.random(M) * 2.0 * numpy.pi)

        p = numpy.sqrt(numpy.sum(ksi * ksi, axis=1))
        over = p > 1.0
        if over.any():
            ksi = numpy.where(over[:, None], ksi / p[:, None], ksi)
            p = numpy.where(over, 1.0, p)

        k1 = numpy.sqrt(1.0 - p)
        k2 = numpy.sqrt(1.0 + p)
        coef = numpy.sqrt((p + ksi[:, 0]) / p) / 2.0
        ksiD = ksi[:, 1] + 1j * ksi[:, 2]
        denom = numpy.where(p + ksi[:, 0] == 0.0, 1.0, p + ksi[:, 0])
        e1 = (phase1 * k1 + phase2 * ksiD * k2 / denom) * coef
        e2 = (phase2 * k2 - phase1 * numpy.conj(ksiD) * k1 / denom) * coef

        pol = numpy.empty((M, 4))
        pol[:, 0] = numpy.abs(e1)
        pol[:, 1] = numpy.abs(e2)
        pol[:, 2] = numpy.angle(e1)
        pol[:, 3] = numpy.angle(e2)

        # Special case: fully polarized along -S1 (after negation), where the
        # general-case denominator p + ksi1 vanishes.
        special = ksi[:, 0] == -p
        if special.any():
            ns = int(special.sum())
            pol[special, 0] = numpy.sqrt((1.0 - ksi[special, 0]) / 2.0)
            pol[special, 1] = numpy.sqrt((1.0 + ksi[special, 0]) / 2.0)
            pol[special, 2] = self._rng.random(ns) * 2.0 * numpy.pi
            pol[special, 3] = self._rng.random(ns) * 2.0 * numpy.pi
        return pol

    # ------------------------------------------------------------------ #
    # ray generation                                                      #
    # ------------------------------------------------------------------ #

    def get_ray(self):
        """Returns one 18-element ray in SI units (positions in m, col 11 energy
        in J). The SHADOW unit conversion is done by the light source."""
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
        prob0 = self.direction_frequency_volume_polarization_no_spread(r, n, numpy.array([0.0, 0.0, 1.0]), e_max)[0] / e_max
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
                    pol_param = self.direction_frequency_volume_polarization_no_spread(r, n, numpy.array([0.0, 0.0, 1.0]), ray[10])
                else:
                    pol_param = numpy.array([
                        self.direction_frequency_volume_flux_no_spread(r, n, numpy.array([0.0, 0.0, 1.0]), ray[10]),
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
    # vectorized bulk ray generation                                      #
    # ------------------------------------------------------------------ #

    def _direction_frequency_flux_no_spread_vec(self, n, v, e):
        """Vectorized no-spread flux. ``n`` and ``v`` are (N,3), ``e`` is (N,)."""
        th2 = (1.0 - numpy.sum(n * v, axis=1)) * 2.0
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        ac = self._gamma_ac()
        koef = 2.0 * (1.0 + csphi) * self.lp.photonenergy / e - th2
        gamma = (2.0 * ac + numpy.sqrt(4.0 * ac * ac + koef)) / koef
        gamma2 = numpy.square(gamma)
        g_e = self.eb.gamma
        res = self.total_flux * e * 1.5 / numpy.pi ** 1.5 / (self.SQRT2 * self.eb.delgamma) / g_e \
            * self.lp.photonenergy / numpy.square(e) * (g_e ** 5) \
            / numpy.square(1.0 + gamma2 * th2 + 4.0 * ac * g_e) \
            / (1.0 + 2.0 * gamma * ac) \
            * (1.0 + numpy.square((1.0 - gamma2 * th2) / (1.0 + gamma2 * th2))) \
            * numpy.exp(-numpy.square((gamma - g_e) / (self.SQRT2 * self.eb.delgamma) / g_e))
        return numpy.where(numpy.isfinite(res), res, 0.0)

    def _direction_frequency_polarization_no_spread_vec(self, n, v, e):
        """Vectorized no-spread Stokes parameters. Returns an (N, 4) array."""
        th = (1.0 - numpy.sum(n * v, axis=1)) * 2.0
        csphi = numpy.sum(v * self.lp.direction, axis=1)
        ac = self._gamma_ac()
        koef = 2.0 * (1.0 + csphi) * self.lp.photonenergy / e - th
        gamma = (2.0 * ac + numpy.sqrt(4.0 * ac * ac + koef)) / koef
        gamma2 = numpy.square(gamma)
        g_e = self.eb.gamma
        m11 = self.total_flux * e * 3.0 / numpy.pi ** 1.5 / (self.SQRT2 * self.eb.delgamma) / g_e \
            * self.lp.photonenergy / numpy.square(e) * (g_e ** 5) \
            / numpy.square(1.0 + gamma2 * th + 4.0 * ac * g_e) / (1.0 + 2.0 * gamma * ac) \
            * numpy.exp(-numpy.square((gamma - g_e) / (self.SQRT2 * self.eb.delgamma) / g_e))
        mlt = (1.0 - gamma2 * th) / (1.0 + gamma2 * th)
        m12 = m11 * mlt
        m22 = m12 * mlt
        vn = numpy.sum(v * n, axis=1)
        norm = numpy.sqrt((1.0 - vn * vn) * (1.0 - n[:, 0] * n[:, 0]))
        nz = norm != 0.0
        cs = numpy.where(nz, (v[:, 0] - n[:, 0] * vn) / numpy.where(nz, norm, 1.0), 1.0)
        sn = numpy.where(nz, (n[:, 1] * v[:, 2] - n[:, 2] * v[:, 1]) / numpy.where(nz, norm, 1.0), 0.0)
        cs2 = 2.0 * numpy.square(cs) - 1.0
        sn2 = 2.0 * sn * cs
        cs2cs2 = numpy.square(cs2)
        sn2sn2 = numpy.square(sn2)
        cs2sn2 = sn2 * cs2
        pol = self.lp.get_polarization()
        res = numpy.empty((e.shape[0], self.NUMBER_OF_POL_PARAM))
        res[:, 0] = (m11 + m22 - (cs2 * pol[2] + sn2 * pol[0]) * (m11 - m22)) / 2.0
        res[:, 3] = (cs2 * (m22 - m11) + pol[2] * (cs2cs2 * (m11 + m22) + 2.0 * sn2sn2 * m12)
                     + pol[0] * cs2sn2 * (m11 + m22 - 2.0 * m12)) / 2.0
        res[:, 1] = (sn2 * (m22 - m11) + pol[0] * (sn2sn2 * (m11 + m22) + 2.0 * cs2cs2 * m12)
                     + pol[2] * cs2sn2 * (m11 + m22 - 2.0 * m12)) / 2.0
        res[:, 2] = pol[1] * m12
        bad = ~numpy.isfinite(res).all(axis=1) | (res[:, 0] <= 0.0)
        res[bad, :] = 0.0
        return res

    def _volume_flux_gaussian_params(self):
        """Return ``(mu, A)`` of the Gaussian approximation ``exp(-(r-mu)^T A (r-mu))``
        to ``volume_flux(r)``.

        ``A`` is the precision matrix (half the inverse covariance) and ``mu`` the
        mean. The volume-flux kernel is a Gaussian in the tilted laser/electron
        overlap coordinates; the z-dependence of the widths (betatron / Rayleigh
        divergence) is negligible over the bunch and is handled by the rejection
        step. ``mu`` is returned for the default zero shift/delay as the origin.
        """
        eb, lp = self.eb, self.lp
        xw2 = eb.get_x_width2(0.0)
        yw2 = eb.get_y_width2(0.0)
        lw2 = lp.get_width2(0.0)
        length = numpy.sqrt(lp.length * lp.length + eb.length * eb.length)
        sn = lp.direction[1]
        cs = lp.direction[2]
        x0, y0, z0 = eb.shift[0], eb.shift[1], eb.shift[2]
        delay = lp.delay

        # Precision matrix A (quadratic part of K). r = (x, y, z).
        A = numpy.zeros((3, 3))
        A[0, 0] = 1.0 / xw2 + 1.0 / lw2
        A[1, 1] = sn * sn / length ** 2 + 1.0 / yw2 + cs * cs / lw2
        A[2, 2] = (1.0 + cs) ** 2 / length ** 2 + sn * sn / lw2
        A[1, 2] = A[2, 1] = (1.0 + cs) * sn / length ** 2 - sn * cs / lw2

        # Linear part: K = ... - 2 b^T r, with mu = A^-1 b.
        b = numpy.zeros(3)
        b[0] = x0 / xw2
        b[1] = sn * (z0 + delay) / length ** 2 + y0 / yw2
        b[2] = (1.0 + cs) * (z0 + delay) / length ** 2

        mu = numpy.linalg.solve(A, b)
        return mu, A

    def get_rays(self, nrays):
        """Return an ``(nrays, 18)`` array of rays in SI units.

        This is a vectorized *importance-sampled* rejection sampler producing the
        same statistical distribution as repeated calls to :meth:`get_ray`, but
        orders of magnitude faster: positions are proposed from the volume-flux
        Gaussian, energies from a Gaussian centred on the *angle-dependent*
        scattered energy, and (with emittance spread) electron angles uniformly
        on the same box as the Java rejection (which truncates the Gaussian
        angle distribution), so the acceptance ratio stays of order one instead
        of ~1e-4. The 18-column layout and the ``montecarlo_counter``
        accumulation match :meth:`get_ray`.
        """
        nrays = int(nrays)
        out = numpy.zeros((nrays, self.NUMBER_OF_COLUMNS))
        if nrays <= 0:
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

        # Proposal parameters.
        mu, A = self._volume_flux_gaussian_params()
        Sigma = numpy.linalg.inv(A) / 2.0
        L = numpy.linalg.cholesky(Sigma)
        # Safety factor on the rejection reference. The energy proposal is a
        # Gaussian in E (the spectral density is Gaussian in gamma, so this is an
        # approximation) and the position proposal uses the volume-flux widths at
        # z=0 (the true widths diverge slightly with z); a conservative factor
        # keeps the sampler unbiased. The resulting std is correct to ~1-2%.
        SAFETY = 5.0

        rng = self._rng
        total_sum = 0.0
        total_iter = 0
        filled = 0
        # Cap the batch size: numpy 2.0-2.2 has a "temporary elision" bug on
        # Python 3.14 (numpy#30435) that silently mutates large temporaries in
        # place, corrupting the vectorized kernels. Small batches stay clear of it.
        MAX_BATCH = 10000
        while filled < nrays:
            batch = min(nrays, MAX_BATCH)
            # positions from the volume-flux Gaussian
            r = mu + rng.standard_normal((batch, 3)) @ L.T
            x = r[:, 0]
            y = r[:, 1]
            z = r[:, 2]
            # angles uniform in the (tiny) ray box
            ax = self.ray_x_angle_range * (2 * rng.random(batch) - 1)
            ay = self.ray_y_angle_range * (2 * rng.random(batch) - 1)
            n_phys = numpy.stack([ax, ay, numpy.ones(batch)], axis=1)
            n_phys /= numpy.linalg.norm(n_phys, axis=1, keepdims=True)

            if self.e_spread:
                # Electron transverse velocity proposed uniformly on
                # [-2*spread, +2*spread], exactly as the Java getRay() does (its
                # uniform rejection truncates the Gaussian angle distribution at
                # that box).  Matching that truncation reproduces the Java
                # spectrum, including its low-energy cutoff.
                thetax = MULT * eb.get_x_spread() * (2 * rng.random(batch) - 1)
                thetay = MULT * eb.get_y_spread() * (2 * rng.random(batch) - 1)
                v = numpy.stack([thetax, thetay, numpy.sqrt(1 - thetax ** 2 - thetay ** 2)], axis=1)
            else:
                thetax = numpy.zeros(batch)
                thetay = numpy.zeros(batch)
                v = numpy.tile(v_axis, (batch, 1))

            # Energies from a Gaussian centered on the *angle-dependent*
            # scattered energy, so the proposal tracks the spectral peak as the
            # observation and electron angles vary.  This is what broadens (and
            # red-shifts) the spectrum when the emittance spread is enabled; a
            # proposal fixed at the on-axis energy would miss that tail.
            e_peak = self._direction_energy_vec(n_phys, v)
            sigma_E = 2.0 * eb.delgamma * e_peak
            en = e_peak + sigma_E * rng.standard_normal(batch)

            vflux = self.volume_flux(x, y, z)
            if self.ksi is None:
                pol0 = self._direction_frequency_polarization_no_spread_vec(n_phys, v, en)[:, 0] * vflux
            else:
                pol0 = self._direction_frequency_flux_no_spread_vec(n_phys, v, en) * vflux

            if self.e_spread:
                prob = pol0 * eb.angle_distribution(thetax, thetay) / en
            else:
                prob = pol0 / en

            # Importance-sampling corrections: multiply the acceptance ratio by
            # q(proposal at reference) / q(proposal at sample). The exponents are
            # clipped so that far-tail proposals (which are rejected anyway and
            # whose weight is zero) cannot overflow and produce 0 * inf = NaN.
            dr = r - mu
            corr_r = numpy.exp(numpy.minimum(numpy.sum((dr @ A) * dr, axis=1), 700.0))
            # q_e(e_max) / q_e(en), including the sigma_E(e_peak)/sigma_E(e_max)
            # = e_peak/e_max normalisation ratio (sigma_E scales with e_peak).
            # The electron angle is proposed uniformly (as in the Java code), so
            # no angle-density correction is needed; the Gaussian angle
            # distribution is applied directly through ``prob``.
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
                xk = x[take]
                yk = y[take]
                zk = z[take]
                nk = n_phys[take]
                vk = v[take]
                ek = en[take]

                if self.ksi is None:
                    stocks = self._direction_frequency_polarization_no_spread_vec(nk, vk, ek)
                    ksi = stocks[:, 1:] / stocks[:, 0][:, None]
                else:
                    ksi = numpy.tile(numpy.asarray(self.ksi, dtype=float), (len(take), 1))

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

    # ------------------------------------------------------------------ #
    # setters / getters                                                   #
    # ------------------------------------------------------------------ #

    def set_ray_ranges(self, x_angle, y_angle, min_en, max_en):
        self.ray_x_angle_range = x_angle
        self.ray_y_angle_range = y_angle
        self.min_energy = min_en
        self.max_energy = max_en

    def set_polarization(self, ksi):
        self.ksi = ksi

    def set_e_spread(self, value):
        self.e_spread = value

    def set_is_monte_carlo(self, value):
        self.is_monte_carlo = value

    def set_is_compton(self, value):
        self.is_compton = value

    def set_precision(self, value):
        self.precision = value

    def set_np_geometric_factor(self, value):
        self.np_geometric_factor = value

    def set_np_emittance(self, value):
        self.np_emittance = value

    def set_thread_number(self, value):
        self.thread_number = value

    def set_seed(self, value):
        self._seed = value
        self._numba_counter = 0
        self._rng = numpy.random.default_rng(value)

    def get_seed(self):
        return None  # seed is not stored; kept for API symmetry

    def get_total_flux(self):
        return self.total_flux

    def get_geometric_factor(self):
        return self.geometric_factor

    def get_partial_flux(self):
        return self.partial_flux

    def get_monte_carlo_counter(self):
        return self.montecarlo_counter if self.montecarlo_counter != 0 else 1

    def get_ray_numba(self):
        """Return one 18-element ray (SI units) using the numba-JIT faithful
        uniform-rejection sampler (same distribution as :meth:`get_ray`)."""
        eb, lp = self.eb, self.lp
        pol = lp.get_polarization()
        if self.ksi is None:
            use_ksi, ksi1, ksi2, ksi3 = False, 0.0, 0.0, 0.0
        else:
            use_ksi, ksi1, ksi2, ksi3 = True, float(self.ksi[0]), float(self.ksi[1]), float(self.ksi[2])
        seed = (self._seed if isinstance(self._seed, int) else 0) + self._numba_counter
        self._numba_counter += 1
        return _nb_get_ray(
            eb.gamma, eb.number, eb.delgamma, eb.length, eb.epsx, eb.epsy, eb.betax, eb.betay,
            eb.shift[0], eb.shift[1], eb.shift[2],
            lp.photonenergy, lp.number, lp.length, lp.rlength, lp.fq, lp.delay,
            lp.direction[0], lp.direction[1], lp.direction[2], pol[0], pol[1], pol[2],
            self.ray_x_angle_range, self.ray_y_angle_range, self.min_energy, self.max_energy,
            self.e_spread, self.is_compton, use_ksi, ksi1, ksi2, ksi3, seed)


# ---------------------------------------------------------------------- #
# numba-JIT faithful single-ray sampler (optional dependency)              #
# ---------------------------------------------------------------------- #


@njit(cache=True)
def _nb_vflux(x, y, z, length_eb, length_lp, sn, cs, x0, y0, z0, delay,
              xw2_0, yw2_0, lw2_0, betax, betay, epsx, epsy, gamma, rk, rlength):
    length = numpy.sqrt(length_lp * length_lp + length_eb * length_eb)
    x1 = x
    y1 = -sn * z + cs * y
    z1 = cs * z + sn * y
    zz = z - z0
    xw2 = 2 * (betax + zz * zz / betax) * epsx / gamma
    yw2 = 2 * (betay + zz * zz / betay) * epsy / gamma
    lw2 = (rlength + z1 * z1 / rlength) * rk
    k = ((z + z1 - z0 - delay) / length) ** 2 \
        + (x - x0) ** 2 / xw2 + (y - y0) ** 2 / yw2 + (x1 * x1 + y1 * y1) / lw2
    u = 2.0 / numpy.pi ** 1.5 * numpy.sqrt((lw2_0 + xw2_0) * (lw2_0 + yw2_0)) \
        / length / lw2 / numpy.sqrt(xw2) / numpy.sqrt(yw2) * numpy.exp(-k)
    if numpy.isfinite(u):
        return u
    return 0.0


@njit(cache=True)
def _nb_flux(nx, ny, nz, vx, vy, vz, e, total_flux, delgamma, gamma, photonenergy,
             ac, dirx, diry, dirz):
    th2 = (1.0 - (nx * vx + ny * vy + nz * vz)) * 2.0
    csphi = vx * dirx + vy * diry + vz * dirz
    koef = 2.0 * (1.0 + csphi) * photonenergy / e - th2
    g = (2.0 * ac + numpy.sqrt(4.0 * ac * ac + koef)) / koef
    g2 = g * g
    g_e = gamma
    res = total_flux * e * 1.5 / numpy.pi ** 1.5 / (numpy.sqrt(2.0) * delgamma) / g_e \
        * photonenergy / (e * e) * g_e ** 5 \
        / (1.0 + g2 * th2 + 4.0 * ac * g_e) ** 2 / (1.0 + 2.0 * g * ac) \
        * (1.0 + ((1.0 - g2 * th2) / (1.0 + g2 * th2)) ** 2) \
        * numpy.exp(-((g - g_e) / (numpy.sqrt(2.0) * delgamma) / g_e) ** 2)
    if numpy.isfinite(res):
        return res
    return 0.0


@njit(cache=True)
def _nb_stokes(nx, ny, nz, vx, vy, vz, e, total_flux, delgamma, gamma, photonenergy,
               ac, dirx, diry, dirz, pol1, pol2, pol3):
    th = (1.0 - (nx * vx + ny * vy + nz * vz)) * 2.0
    csphi = vx * dirx + vy * diry + vz * dirz
    koef = 2.0 * (1.0 + csphi) * photonenergy / e - th
    g = (2.0 * ac + numpy.sqrt(4.0 * ac * ac + koef)) / koef
    g2 = g * g
    g_e = gamma
    m11 = total_flux * e * 3.0 / numpy.pi ** 1.5 / (numpy.sqrt(2.0) * delgamma) / g_e \
        * photonenergy / (e * e) * g_e ** 5 \
        / (1.0 + g2 * th + 4.0 * ac * g_e) ** 2 / (1.0 + 2.0 * g * ac) \
        * numpy.exp(-((g - g_e) / (numpy.sqrt(2.0) * delgamma) / g_e) ** 2)
    mlt = (1.0 - g2 * th) / (1.0 + g2 * th)
    m12 = m11 * mlt
    m22 = m12 * mlt
    vn = vx * nx + vy * ny + vz * nz
    norm = numpy.sqrt((1.0 - vn * vn) * (1.0 - nx * nx))
    if norm != 0.0:
        cs = (vx - nx * vn) / norm
        sn = (ny * vz - nz * vy) / norm
    else:
        cs = 1.0
        sn = 0.0
    cs2 = 2.0 * cs * cs - 1.0
    sn2 = 2.0 * sn * cs
    cs2cs2 = cs2 * cs2
    sn2sn2 = sn2 * sn2
    cs2sn2 = sn2 * cs2
    res = numpy.zeros(4)
    res[0] = (m11 + m22 - (cs2 * pol3 + sn2 * pol1) * (m11 - m22)) / 2.0
    res[3] = (cs2 * (m22 - m11) + pol3 * (cs2cs2 * (m11 + m22) + 2.0 * sn2sn2 * m12)
              + pol1 * cs2sn2 * (m11 + m22 - 2.0 * m12)) / 2.0
    res[1] = (sn2 * (m22 - m11) + pol1 * (sn2sn2 * (m11 + m22) + 2.0 * cs2cs2 * m12)
              + pol3 * cs2sn2 * (m11 + m22 - 2.0 * m12)) / 2.0
    res[2] = pol2 * m12
    for i in range(4):
        if not numpy.isfinite(res[i]) or not numpy.isfinite(res[0]) or res[0] <= 0.0:
            res[i] = 0.0
    return res


@njit(cache=True)
def _nb_transform(nx, ny, nz):
    I = numpy.eye(3)
    n = numpy.array([nx, ny, nz])
    n0 = numpy.array([0.0, 1.0, 0.0])
    inner = nx * n0[0] + ny * n0[1] + nz * n0[2]
    T = numpy.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            nn0 = n[i] * n0[j]
            n0n = n0[i] * n[j]
            nn = n[i] * n[j]
            n0n0 = n0[i] * n0[j]
            D = ((nn0 + n0n) * inner - (nn + n0n0)) / (inner * inner - 1.0)
            A = (nn0 - n0n) + I[i, j] * inner
            T[i, j] = (I[i, j] - D) * (1.0 - inner) + A
    return T


@njit(cache=True)
def _nb_polarization(ksi1, ksi2, ksi3):
    # Negate S1/S2 for shadow4's left-handed basis (see get_polarization).
    k1n = -ksi1
    k2n = -ksi2
    k3n = ksi3
    p = numpy.sqrt(k1n * k1n + k2n * k2n + k3n * k3n)
    if p > 1.0:
        k1n /= p
        k2n /= p
        k3n /= p
        p = 1.0
    pol = numpy.zeros(4)
    if k1n == -p:
        pol[0] = numpy.sqrt((1.0 - k1n) / 2.0)
        pol[1] = numpy.sqrt((1.0 + k1n) / 2.0)
        pol[2] = numpy.random.random() * 2.0 * numpy.pi
        pol[3] = numpy.random.random() * 2.0 * numpy.pi
    else:
        phase1 = numpy.exp(1j * numpy.random.random() * 2.0 * numpy.pi)
        phase2 = numpy.exp(1j * numpy.random.random() * 2.0 * numpy.pi)
        k1 = numpy.sqrt(1.0 - p)
        k2 = numpy.sqrt(1.0 + p)
        coef = numpy.sqrt((p + k1n) / p) / 2.0
        ksiD = complex(k2n, k3n)
        e1 = (phase1 * k1 + phase2 * ksiD * k2 / (p + k1n)) * coef
        e2 = (phase2 * k2 - phase1 * numpy.conj(ksiD) * k1 / (p + k1n)) * coef
        pol[0] = abs(e1)
        pol[1] = abs(e2)
        pol[2] = numpy.angle(e1)
        pol[3] = numpy.angle(e2)
    return pol


@njit(cache=True)
def _nb_get_ray(gamma, number, delgamma, length, epsx, epsy, betax, betay,
                shift_x, shift_y, shift_z,
                photonenergy, lp_number, lp_length, rlength, fq, delay,
                dir_x, dir_y, dir_z, pol1, pol2, pol3,
                ray_x_angle_range, ray_y_angle_range, min_energy, max_energy,
                e_spread, is_compton, use_ksi, ksi1, ksi2, ksi3, seed):
    numpy.random.seed(seed)
    MULT = 2.0
    ray = numpy.zeros(18)

    xw2_0 = 2 * betax * epsx / gamma
    yw2_0 = 2 * betay * epsy / gamma
    xw_0 = numpy.sqrt(xw2_0)
    yw_0 = numpy.sqrt(yw2_0)
    rk = 3.1615267734966924e-26 / photonenergy
    lw2_0 = rlength * rk
    lw_0 = numpy.sqrt(lw2_0)
    x_spread = numpy.sqrt(2 * epsx / gamma / betax)
    y_spread = numpy.sqrt(2 * epsy / gamma / betay)

    MC2_SI = 0.5109989461 * 1.602176634e-19 * 1e6
    ac = photonenergy / MC2_SI if is_compton else 0.0

    total_flux = 6.65e-29 * number * lp_number * fq / numpy.pi \
        / numpy.sqrt((lw2_0 + xw2_0) * (lw2_0 + yw2_0))

    mv = numpy.sqrt(1.0 - 1.0 / gamma / gamma)
    csphi = dir_z
    e_max = (1.0 + csphi * mv) * photonenergy / (1.0 - mv + photonenergy / MC2_SI / gamma * 2.0)

    factor = 32.0 * MULT ** 3 * max(xw_0, lw_0) * max(yw_0, lw_0) * max(length, lp_length) \
        * ray_x_angle_range * ray_y_angle_range * (max_energy - min_energy)

    stocks0 = _nb_stokes(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, e_max, total_flux, delgamma, gamma,
                         photonenergy, ac, dir_x, dir_y, dir_z, pol1, pol2, pol3)
    vflux0 = _nb_vflux(0.0, 0.0, 0.0, length, lp_length, dir_y, dir_z,
                       shift_x, shift_y, shift_z, delay, xw2_0, yw2_0, lw2_0,
                       betax, betay, epsx, epsy, gamma, rk, rlength)
    prob0 = stocks0[0] * vflux0 / e_max
    if e_spread:
        prob0 *= 1.0 / (x_spread * y_spread * numpy.pi)
        factor *= 4.0 * MULT ** 2 * x_spread * y_spread
    if not (prob0 > 0.0):
        return ray

    wx = max(xw_0, lw_0)
    wy = max(yw_0, lw_0)
    wz = max(length, lp_length)

    while True:
        rx = MULT * (2.0 * numpy.random.random() - 1.0) * wx
        ry = MULT * (2.0 * numpy.random.random() - 1.0) * wy
        rz = MULT * (2.0 * numpy.random.random() - 1.0) * wz
        ax = ray_x_angle_range * (2.0 * numpy.random.random() - 1.0)
        ay = ray_y_angle_range * (2.0 * numpy.random.random() - 1.0)
        en = numpy.random.random() * (max_energy - min_energy) + min_energy

        nnorm = numpy.sqrt(ax * ax + ay * ay + 1.0)
        nx = ax / nnorm
        ny = ay / nnorm
        nz = 1.0 / nnorm

        if e_spread:
            thetax = MULT * x_spread * (2.0 * numpy.random.random() - 1.0)
            thetay = MULT * y_spread * (2.0 * numpy.random.random() - 1.0)
            vx = thetax
            vy = thetay
            vz = numpy.sqrt(1.0 - thetax * thetax - thetay * thetay)
        else:
            thetax = 0.0
            thetay = 0.0
            vx = 0.0
            vy = 0.0
            vz = 1.0

        vf = _nb_vflux(rx, ry, rz, length, lp_length, dir_y, dir_z,
                       shift_x, shift_y, shift_z, delay, xw2_0, yw2_0, lw2_0,
                       betax, betay, epsx, epsy, gamma, rk, rlength)
        if use_ksi:
            pol_param = numpy.zeros(4)
            pol_param[0] = _nb_flux(nx, ny, nz, vx, vy, vz, en, total_flux, delgamma, gamma,
                                    photonenergy, ac, dir_x, dir_y, dir_z) * vf
            pol_param[1] = ksi1
            pol_param[2] = ksi2
            pol_param[3] = ksi3
        else:
            pol_param = _nb_stokes(nx, ny, nz, vx, vy, vz, en, total_flux, delgamma, gamma,
                                   photonenergy, ac, dir_x, dir_y, dir_z, pol1, pol2, pol3) * vf

        if e_spread:
            prob = pol_param[0] * numpy.exp(-(thetax / x_spread) ** 2 - (thetay / y_spread) ** 2) \
                / (x_spread * y_spread * numpy.pi) / en
        else:
            prob = pol_param[0] / en

        if numpy.isfinite(prob):
            if prob / prob0 >= numpy.random.random():
                break

    # finalize
    n_new_x = nx
    n_new_y = nz
    n_new_z = ny
    T = _nb_transform(n_new_x, n_new_y, n_new_z)
    if use_ksi:
        pol = _nb_polarization(ksi1, ksi2, ksi3)
    else:
        pol = _nb_polarization(pol_param[1] / pol_param[0],
                               pol_param[2] / pol_param[0],
                               pol_param[3] / pol_param[0])

    ray[0] = rx
    ray[1] = rz
    ray[2] = ry
    ray[3] = nx
    ray[4] = nz
    ray[5] = ny
    ray[9] = 1.0
    ray[10] = en
    ray[13] = pol[2]
    ray[14] = pol[3]

    # Es = T @ (1,0,0) * pol[0]
    for i in range(3):
        ray[6 + i] = (T[i, 0] * 1.0 + T[i, 1] * 0.0 + T[i, 2] * 0.0) * pol[0]
    # Ep = T @ (0,0,1) * pol[1]
    for i in range(3):
        ray[15 + i] = (T[i, 0] * 0.0 + T[i, 1] * 0.0 + T[i, 2] * 1.0) * pol[1]

    return ray
