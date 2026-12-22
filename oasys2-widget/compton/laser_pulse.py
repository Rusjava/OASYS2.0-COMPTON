"""
Laser pulse properties (SI units), ported from the Java `LaserPulse`.

Pure Python/numpy; no OASYS or shadow4 dependency.
"""

import numpy

from .electron_bunch import E

__all__ = ["LaserPulse", "HC"]

# Reduced Planck constant times the speed of light (hc/2pi), J*m.
HC = 3.1615267734966924e-26


class LaserPulse:
    """Laser pulse parameters and derived quantities.

    ``direction`` is a 3-vector, tilted from +z toward +y (the laser-electron
    crossing angle). ``polarization`` is the Stokes vector (ksi1, ksi2, ksi3).
    """

    def __init__(self, photonenergy=1.204 * E, pulse_energy=0.1, length=1.5e-3,
                 rlength=0.35e-3, fq=1000.0, delay=0.0, polarization=(1.0, 0.0, 0.0),
                 direction=None):
        self.photonenergy = photonenergy
        self.length = length
        self.rlength = rlength
        self.fq = fq
        self.delay = delay
        self.polarization = list(polarization)
        if direction is None:
            self.direction = numpy.array([0.0, numpy.sin(0.052), numpy.cos(0.052)])
        else:
            self.direction = numpy.array(direction, dtype=float)
        self.rk = HC / photonenergy
        self.number = pulse_energy / photonenergy

    def clone(self):
        return LaserPulse(self.photonenergy, self.pulse_energy(), self.length,
                          self.rlength, self.fq, self.delay,
                          tuple(self.polarization), self.direction.copy())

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

    # ---- photon energy ----

    def set_photon_energy(self, e):
        self.photonenergy = e
        self.rk = HC / e

    def get_photon_energy(self):
        return self.photonenergy

    # ---- pulse energy / photon number ----

    def set_photon_number(self, n):
        self.number = n

    def get_photon_number(self):
        return self.number

    def set_pulse_energy(self, e):
        self.number = e / self.photonenergy

    def pulse_energy(self):
        return self.number * self.photonenergy

    def get_polarization(self):
        return list(self.polarization)

    def set_polarization(self, ksi1, ksi2, ksi3):
        self.polarization = [ksi1, ksi2, ksi3]
