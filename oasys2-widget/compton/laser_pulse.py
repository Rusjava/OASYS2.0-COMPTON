"""
Laser pulse properties (SI units), ported from the Java `LaserPulse`.

Pure Python/numpy; no OASYS or shadow4 dependency.
"""

import numpy

from .electron_bunch import E

__all__ = ["LaserPulse", "HC", "C"]

# Reduced Planck constant times the speed of light (hc/2pi), J*m.
HC = 3.1615267734966924e-26

# Speed of light, m/s.
C = 299792458.0


class LaserPulse:
    """Laser pulse parameters and derived quantities.

    ``direction`` is a 3-vector, tilted from +z toward +y (the laser-electron
    crossing angle). ``polarization`` is the Stokes vector (ksi1, ksi2, ksi3).

    Besides the plain Stokes parameters, :meth:`set_polarization` decomposes
    the field into the two orthonormal polarization components ``A1/A2`` with
    intensities ``KA1/KA2`` (used by the non-linear source), and the pulse
    intensity (average and coordinate-dependent) is available for the
    non-linear flux map.
    """

    def __init__(self, photonenergy=1.204 * E, pulse_energy=0.1, length=1.5e-3,
                 rlength=0.35e-3, fq=1000.0, delay=0.0, polarization=(1.0, 0.0, 0.0),
                 direction=None):
        self.photonenergy = photonenergy
        self.length = length
        self.rlength = rlength
        self.fq = fq
        self.delay = delay
        if direction is None:
            self.direction = numpy.array([0.0, numpy.sin(0.052), numpy.cos(0.052)])
        else:
            self.direction = numpy.array(direction, dtype=float)
        self.rk = HC / photonenergy
        self.number = pulse_energy / photonenergy

        # Polarization decomposition (A1/A2/KA1/KA2/p) and average intensity.
        self._A1 = [numpy.zeros(3), numpy.zeros(3)]
        self._A2 = [numpy.zeros(3), numpy.zeros(3)]
        self._KA1 = numpy.zeros(2)
        self._KA2 = numpy.zeros(2)
        self._p = 0.0
        self._intensity = 0.0
        self.set_polarization(polarization[0], polarization[1], polarization[2])
        self.set_average_intensity()

    def clone(self):
        lp = LaserPulse(self.photonenergy, self.pulse_energy(), self.length,
                        self.rlength, self.fq, self.delay,
                        tuple(self.polarization), self.direction.copy())
        return lp

    # ---- width ----
    #
    # The width is the 1/e intensity radius (sqrt(2)*sigma, where sigma is the
    # rms), so the transverse intensity/density profile is exp(-r^2/w^2).

    def get_width(self, z):
        """Return the 1/e intensity radius at position z."""
        return numpy.sqrt((self.rlength + z * z / self.rlength) * self.rk)

    def get_width2(self, z):
        """Return the 1/e intensity radius squared at position z."""
        return (self.rlength + z * z / self.rlength) * self.rk

    def set_width(self, w):
        """Set the 1/e intensity radius."""
        self.rlength = w * w / self.rk
        self.set_average_intensity()

    # ---- photon energy ----

    def set_photon_energy(self, e):
        self.photonenergy = e
        self.rk = HC / e

    def get_photon_energy(self):
        return self.photonenergy

    # ---- pulse energy / photon number ----

    def set_photon_number(self, n):
        self.number = n
        self.set_average_intensity()

    def get_photon_number(self):
        return self.number

    def set_pulse_energy(self, e):
        self.number = e / self.photonenergy
        self.set_average_intensity()

    def pulse_energy(self):
        return self.number * self.photonenergy

    def set_length(self, length):
        self.length = length
        self.set_average_intensity()

    def get_length(self):
        return self.length

    def set_rlength(self, rlength):
        self.rlength = rlength
        self.set_average_intensity()

    def get_rlength(self):
        return self.rlength

    def set_delay(self, delay):
        self.delay = delay

    def get_delay(self):
        return self.delay

    # ---- polarization (Stokes) ----

    def get_polarization(self):
        return list(self.polarization)

    def get_p(self):
        """Degree of polarization p = sqrt(ksi1^2 + ksi2^2 + ksi3^2)."""
        return self._p

    def get_a1(self):
        """The two real parts of the orthonormal polarization components."""
        return [self._A1[0].copy(), self._A1[1].copy()]

    def get_a2(self):
        """The two imaginary parts of the orthonormal polarization components."""
        return [self._A2[0].copy(), self._A2[1].copy()]

    def get_ka1(self):
        return self._KA1.copy()

    def get_ka2(self):
        return self._KA2.copy()

    def set_polarization(self, ksi1, ksi2, ksi3):
        self.polarization = [ksi1, ksi2, ksi3]
        p = numpy.sqrt(ksi1 * ksi1 + ksi2 * ksi2 + ksi3 * ksi3)
        self._p = p
        t = numpy.array([ksi3 + p, ksi3 - p])
        coef = numpy.array([numpy.sqrt((1 + p) / 2), numpy.sqrt((1 - p) / 2)])
        for s in range(2):
            h = numpy.sqrt(ksi1 * ksi1 + ksi2 * ksi2 + t[s] * t[s])
            if p == 0:
                # Unpolarized: special treatment.
                AA1 = numpy.array([1.0, 1.0 - 2.0 * s, 0.0]) / numpy.sqrt(2.0)
                AA2 = numpy.zeros(3)
            else:
                if h == 0:
                    AA1 = numpy.array([1.0, 0.0, 0.0])
                    AA2 = numpy.zeros(3)
                else:
                    AA1 = numpy.array([ksi1, t[s], 0.0]) / h
                    AA2 = numpy.array([-ksi2, 0.0, 0.0]) / h
            B1, B2 = self.get_orthogonal_polarization_vectors(AA1, AA2)
            self._A1[s] = B1 * coef[s]
            self._A2[s] = B2 * coef[s]
            self._KA1[s] = numpy.dot(self._A1[s], self._A1[s])
            self._KA2[s] = numpy.dot(self._A2[s], self._A2[s])

    def get_orthogonal_polarization_vectors(self, AA1, AA2):
        """Orthogonalization of the real and imaginary parts of a complex vector."""
        if numpy.dot(AA1, AA2) == 0:
            return AA1.copy(), AA2.copy()
        a1 = numpy.dot(AA1, AA1)
        a2 = numpy.dot(AA2, AA2)
        M = numpy.abs(a1 - a2) / numpy.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2
                                            + 4.0 * numpy.dot(AA1, AA2) ** 2)
        c1 = numpy.sqrt((1 + M) / 2)
        c2 = numpy.sqrt((1 - M) / 2)
        B1 = numpy.array([c1 * AA1[0] - c2 * AA2[0], c1 * AA1[1] - c2 * AA2[1], 0.0])
        B2 = numpy.array([c1 * AA2[0] + c2 * AA1[0], c1 * AA2[1] + c2 * AA1[1], 0.0])
        return B1, B2

    def get_phase_weighted_polarization_vectors2(self, phase):
        """Orthogonalized real/imaginary parts of a linear superposition of the
        two independent polarization states with a mutual phase."""
        ff = numpy.array([numpy.cos(phase) * numpy.sqrt(2.0),
                          numpy.sin(phase) * numpy.sqrt(2.0)])
        B1 = numpy.zeros(3)
        B2 = numpy.zeros(3)
        for s in range(2):
            B1 = B1 + self._A1[s] * ff[s]
            B2 = B2 + self._A2[s] * ff[s]
        return self.get_orthogonal_polarization_vectors(B1, B2)

    # ---- intensity ----

    def get_average_intensity(self):
        """Average pulse intensity, W/m^2."""
        return self._intensity

    def set_average_intensity(self):
        self._intensity = self.pulse_energy() / self.length / self.get_width2(0.0) \
            / numpy.pi / numpy.sqrt(numpy.pi) * C

    def get_intensity(self, r):
        """Coordinate-dependent pulse intensity, W/m^2 (``r`` is a 3-vector)."""
        r = numpy.asarray(r, dtype=float)
        return self.pulse_energy() * self.t_spatial_distribution(r) \
            * self.l_spatial_distribution(r) * C

    # ---- spatial distributions ----

    def t_spatial_distribution(self, r):
        """Transversal spatial distribution of photons in the pulse (r in laser frame)."""
        r = numpy.asarray(r, dtype=float)
        if r.ndim == 1:
            K = (r[0] ** 2 + r[1] ** 2) / self.get_width2(r[2])
            return numpy.exp(-K) / self.get_width2(r[2]) / numpy.pi
        K = (r[:, 0] ** 2 + r[:, 1] ** 2) / self.get_width2(r[:, 2])
        return numpy.exp(-K) / self.get_width2(r[:, 2]) / numpy.pi

    def l_spatial_distribution(self, r):
        """Longitudinal spatial distribution of photons in the pulse."""
        r = numpy.asarray(r, dtype=float)
        if r.ndim == 1:
            return numpy.exp(-((r[2] - self.delay) / self.length) ** 2) \
                / self.length / numpy.sqrt(numpy.pi)
        return numpy.exp(-((r[:, 2] - self.delay) / self.length) ** 2) \
            / self.length / numpy.sqrt(numpy.pi)

    # ---- coordinate transformation ----

    def get_transformed_coordinates(self, r):
        """Transform from the electron-bunch frame to the laser-pulse frame.

        Ports the non-linear branch exactly: ``x' = x``, ``y' = -sn*z + cs*y``,
        ``z' = -cs*z - sn*y``.
        """
        r = numpy.asarray(r, dtype=float)
        sn = self.direction[1]
        cs = self.direction[2]
        x = r[0]
        y = -sn * r[2] + cs * r[1]
        z = -cs * r[2] - sn * r[1]
        return numpy.array([x, y, z])

    def get_transformed_coordinates_vec(self, r):
        """Vectorized :meth:`get_transformed_coordinates` (``r`` is (M, 3))."""
        sn = self.direction[1]
        cs = self.direction[2]
        x = r[:, 0]
        y = -sn * r[:, 2] + cs * r[:, 1]
        z = -cs * r[:, 2] - sn * r[:, 1]
        return numpy.stack([x, y, z], axis=1)
