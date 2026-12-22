"""
Electron bunch properties (SI units), ported from the Java `ElectronBunch`.

This module is pure Python/numpy and does not depend on the OASYS or shadow4
runtime, so it can be unit-tested standalone.
"""

import numpy

__all__ = ["ElectronBunch", "E", "MC2"]

# Elementary charge, C (CODATA 2019 exact value).
E = 1.602176634e-19

# Electron rest-mass energy, MeV.
MC2 = 0.5109989461


class ElectronBunch:
    """Electron bunch parameters and derived transverse quantities.

    All lengths are in metres, gamma is the relativistic factor, the emittances
    are rms normalized emittances (m*rad), and ``delgamma`` is the rms relative
    energy spread. The transverse "width" returned by :meth:`get_x_width` etc.
    is the 1/e density radius (sqrt(2)*sigma), so the density is
    exp(-x^2/w^2).
    """

    def __init__(self, gamma=50 / MC2, number=0.2 / E * 1e-9, delgamma=1.25e-3,
                 length=0.0015, epsx=5e-7, epsy=5e-7, betax=0.02, betay=0.02,
                 shift=None):
        self.gamma = gamma
        self.number = number
        self.delgamma = delgamma
        self.length = length
        self.epsx = epsx
        self.epsy = epsy
        self.betax = betax
        self.betay = betay
        self.shift = numpy.zeros(3) if shift is None else numpy.array(shift, dtype=float)

    def clone(self):
        return ElectronBunch(self.gamma, self.number, self.delgamma, self.length,
                             self.epsx, self.epsy, self.betax, self.betay,
                             self.shift.copy())

    # ---- widths and angular spreads ----
    #
    # The width is the 1/e density radius (sqrt(2)*sigma), so get_x_width2
    # returns 2*sigma_x^2 = 2*(beta + z^2/beta)*eps/gamma (eps is the rms
    # normalized emittance). The angular spread is the 1/e width
    # (sqrt(2)*sigma_theta).

    def get_x_width(self, z):
        return numpy.sqrt(2 * (self.betax + z * z / self.betax) * self.epsx / self.gamma)

    def get_x_width2(self, z):
        return 2 * (self.betax + z * z / self.betax) * self.epsx / self.gamma

    def get_x_spread(self):
        return numpy.sqrt(2 * self.epsx / self.gamma / self.betax)

    def get_y_width(self, z):
        return numpy.sqrt(2 * (self.betay + z * z / self.betay) * self.epsy / self.gamma)

    def get_y_width2(self, z):
        return 2 * (self.betay + z * z / self.betay) * self.epsy / self.gamma

    def get_y_spread(self):
        return numpy.sqrt(2 * self.epsy / self.gamma / self.betay)

    def get_width(self, z):
        return numpy.sqrt(self.get_x_width(z) * self.get_y_width(z))

    def get_spread(self):
        return numpy.sqrt(self.get_x_spread() * self.get_y_spread())

    # ---- Gaussian angular distributions ----

    def angle_x_distribution(self, thetax):
        dpx = self.get_x_spread()
        return numpy.exp(-(thetax / dpx) ** 2) / dpx / numpy.sqrt(numpy.pi)

    def angle_y_distribution(self, thetay):
        dpy = self.get_y_spread()
        return numpy.exp(-(thetay / dpy) ** 2) / dpy / numpy.sqrt(numpy.pi)

    def angle_distribution(self, thetax, thetay):
        dpx = self.get_x_spread()
        dpy = self.get_y_spread()
        return numpy.exp(-(thetax / dpx) ** 2 - (thetay / dpy) ** 2) / dpx / dpy / numpy.pi

    # ---- Gaussian spatial / gamma distributions ----

    def t_spatial_distribution(self, r):
        """Transversal spatial distribution of electrons in the Gaussian bunch."""
        r = numpy.asarray(r, dtype=float)
        if r.ndim == 1:
            K = (r[0] - self.shift[0]) ** 2 / self.get_x_width2(r[2] - self.shift[2]) \
                + (r[1] - self.shift[1]) ** 2 / self.get_y_width2(r[2] - self.shift[2])
            return numpy.exp(-K) / self.get_x_width(r[2] - self.shift[2]) \
                / self.get_y_width(r[2] - self.shift[2]) / numpy.pi
        K = (r[:, 0] - self.shift[0]) ** 2 / self.get_x_width2(r[:, 2] - self.shift[2]) \
            + (r[:, 1] - self.shift[1]) ** 2 / self.get_y_width2(r[:, 2] - self.shift[2])
        return numpy.exp(-K) / self.get_x_width(r[:, 2] - self.shift[2]) \
            / self.get_y_width(r[:, 2] - self.shift[2]) / numpy.pi

    def l_spatial_distribution(self, r):
        """Longitudinal Gaussian spatial distribution of electrons in the bunch."""
        r = numpy.asarray(r, dtype=float)
        if r.ndim == 1:
            return numpy.exp(-((r[2] - self.shift[2]) / self.length) ** 2) \
                / self.length / numpy.sqrt(numpy.pi)
        return numpy.exp(-((r[:, 2] - self.shift[2]) / self.length) ** 2) \
            / self.length / numpy.sqrt(numpy.pi)

    def gamma_distribution(self, g):
        """Gaussian distribution of electrons by factor gamma (delgamma is the
        rms relative spread, so the 1/e width is sqrt(2)*delgamma)."""
        g = numpy.asarray(g, dtype=float)
        return 1.0 / (numpy.sqrt(2.0) * self.delgamma) / self.gamma / numpy.sqrt(numpy.pi) \
            * numpy.exp(-((g - self.gamma) / (numpy.sqrt(2.0) * self.delgamma) / self.gamma) ** 2)
