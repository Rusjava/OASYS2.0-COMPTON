"""
Non-linear (multi-harmonic) Compton light source for OASYS 2.0 / shadow4.

Subclasses :class:`compton.compton_light_source.ComptonLightSource`, swapping the
linear :class:`compton.physics.ThompsonSource` engine for the non-linear
:class:`compton.nonlinear_physics.NonLinearThompsonSource` and adding the
harmonic order number.  The non-linear model always includes the Compton recoil
(there is no ``use_compton`` toggle).
"""

import numpy

from .electron_bunch import ElectronBunch, E, MC2
from .laser_pulse import LaserPulse, HC
from .compton_light_source import ComptonLightSource
from .nonlinear_physics import NonLinearThompsonSource

__all__ = ["NonLinearComptonLightSource"]


class NonLinearComptonLightSource(ComptonLightSource):
    """Non-linear laser-electron Compton (Thomson) X-ray source.

    Parameters are the same as :class:`ComptonLightSource`, except that
    ``use_compton`` is removed (Compton is always on) and an additional
    ``order_number`` selects the harmonic order (1 = fundamental, >= 2 for the
    non-linear harmonics).
    """

    def __init__(self, name="Compton Source (non-linear)", nrays=5000, seed=1234567,
                 electron_energy_MeV=50.0,
                 electron_charge_nC=0.2,
                 electron_energy_spread=1.25e-3,
                 electron_length_m=1.5e-3,
                 emittance_x=5e-7,
                 emittance_y=5e-7,
                 betax=0.02,
                 betay=0.02,
                 laser_photon_energy_eV=1.204,
                 laser_pulse_energy_J=0.1,
                 laser_length_m=1.5e-3,
                 laser_rayleigh_m=0.35e-3,
                 laser_repetition_rate=1000.0,
                 crossing_angle_rad=0.052,
                 laser_polarization=(1.0, 0.0, 0.0),
                 ray_x_angle_range=0.0005,
                 ray_y_angle_range=0.0005,
                 min_energy_J=None,
                 max_energy_J=None,
                 order_number=1,
                 use_emittance_spread=False,
                 precision=0.001,
                 np_geometric_factor=50000,
                 np_emittance=30000,
                 polarization=None):

        self._order_number = int(order_number)
        # Compute the order-aware on-axis energy before the base default so the
        # rejection energy window brackets the correct harmonic.
        super().__init__(name=name, nrays=nrays, seed=seed,
                         electron_energy_MeV=electron_energy_MeV,
                         electron_charge_nC=electron_charge_nC,
                         electron_energy_spread=electron_energy_spread,
                         electron_length_m=electron_length_m,
                         emittance_x=emittance_x,
                         emittance_y=emittance_y,
                         betax=betax,
                         betay=betay,
                         laser_photon_energy_eV=laser_photon_energy_eV,
                         laser_pulse_energy_J=laser_pulse_energy_J,
                         laser_length_m=laser_length_m,
                         laser_rayleigh_m=laser_rayleigh_m,
                         laser_repetition_rate=laser_repetition_rate,
                         crossing_angle_rad=crossing_angle_rad,
                         laser_polarization=laser_polarization,
                         ray_x_angle_range=ray_x_angle_range,
                         ray_y_angle_range=ray_y_angle_range,
                         min_energy_J=min_energy_J,
                         max_energy_J=max_energy_J,
                         use_emittance_spread=use_emittance_spread,
                         use_compton=True,
                         precision=precision,
                         np_geometric_factor=np_geometric_factor,
                         np_emittance=np_emittance,
                         polarization=polarization)

    # ------------------------------------------------------------------ #
    # order-aware on-axis energy                                          #
    # ------------------------------------------------------------------ #

    def _on_axis_energy_J(self):
        """Scattered photon energy on-axis for the selected harmonic order."""
        gamma = self._electron_energy_MeV / MC2
        mv = numpy.sqrt(1.0 - 1.0 / gamma / gamma)
        photonenergy = self._laser_photon_energy_eV * E
        csphi = numpy.cos(self._crossing_angle_rad)
        from .nonlinear_physics import AS, C
        rk = HC / photonenergy
        lw2 = self._laser_rayleigh_m * rk
        intensity = self._laser_pulse_energy_J / self._laser_length_m / lw2 \
            / numpy.pi / numpy.sqrt(numpy.pi) * C
        k = photonenergy / HC
        s_intensity = 1e-5 * C * k * k * AS * AS / 8.0 / numpy.pi
        M = intensity / s_intensity * (1.0 + 1.0) * (1.0 - mv) / 4.0
        return float(self._order_number * (1.0 + csphi * mv) * photonenergy
                     / (1.0 - mv + M + photonenergy / (MC2 * E * 1e6) / gamma * 2.0))

    # ------------------------------------------------------------------ #
    # shadow4 interface                                                   #
    # ------------------------------------------------------------------ #

    def _build_engine(self):
        """Build the non-linear physics engine (shared by ``calculate_rays``)."""
        seed = self.get_seed()
        if seed == 0:
            seed = None
        ts = NonLinearThompsonSource(self._build_laser_pulse(), self._build_electron_bunch(),
                                     seed=seed, order_number=self._order_number)
        ts.set_ray_ranges(self._ray_x_angle_range, self._ray_y_angle_range,
                          self._min_energy_J, self._max_energy_J)
        ts.set_e_spread(self._use_emittance_spread)
        ts.set_precision(self._precision)
        ts.set_np_geometric_factor(self._np_geometric_factor)
        ts.set_np_emittance(self._np_emittance)
        if self._polarization is not None:
            ts.set_polarization(self._polarization)
        return ts

    def calculate_rays(self):
        """Returns a numpy array ``(nrays, 18)`` with the sampled rays in shadow4
        conventions (positions in cm, wavenumber in cm^-1)."""
        rays = self._build_engine().get_rays(self.get_nrays())

        # Convert to shadow4 units.
        rays[:, 0:3] *= 1e2               # positions: m -> cm
        rays[:, 10] *= 1e-2 / HC          # energy [J] -> wavenumber [cm^-1]
        rays[:, 11] = numpy.arange(rays.shape[0]) + 1  # ray index

        return rays

    def to_python_code(self):
        """Returns a Python script reproducing this source."""
        txt = "\n#\n#\n#"
        txt += "\nfrom compton.nonlinear_light_source import NonLinearComptonLightSource"
        txt += "\nlight_source = NonLinearComptonLightSource(name='%s', nrays=%d, seed=%d," % \
               (self.get_name(), self.get_nrays(), self.get_seed())
        txt += "\n    electron_energy_MeV=%g," % self._electron_energy_MeV
        txt += "\n    electron_charge_nC=%g," % self._electron_charge_nC
        txt += "\n    electron_energy_spread=%g," % self._electron_energy_spread
        txt += "\n    electron_length_m=%g," % self._electron_length_m
        txt += "\n    emittance_x=%g, emittance_y=%g," % (self._emittance_x, self._emittance_y)
        txt += "\n    betax=%g, betay=%g," % (self._betax, self._betay)
        txt += "\n    laser_photon_energy_eV=%g," % self._laser_photon_energy_eV
        txt += "\n    laser_pulse_energy_J=%g," % self._laser_pulse_energy_J
        txt += "\n    laser_length_m=%g," % self._laser_length_m
        txt += "\n    laser_rayleigh_m=%g," % self._laser_rayleigh_m
        txt += "\n    laser_repetition_rate=%g," % self._laser_repetition_rate
        txt += "\n    crossing_angle_rad=%g," % self._crossing_angle_rad
        txt += "\n    laser_polarization=%s," % repr(tuple(self._laser_polarization))
        txt += "\n    ray_x_angle_range=%g, ray_y_angle_range=%g," % (self._ray_x_angle_range, self._ray_y_angle_range)
        txt += "\n    min_energy_J=%g, max_energy_J=%g," % (self._min_energy_J, self._max_energy_J)
        txt += "\n    order_number=%d," % self._order_number
        txt += "\n    use_emittance_spread=%r," % self._use_emittance_spread
        txt += "\n    precision=%g," % self._precision
        txt += "\n    np_geometric_factor=%d, np_emittance=%d)" % (self._np_geometric_factor, self._np_emittance)
        txt += "\nbeam = light_source.get_beam()"
        return txt

    def get_info(self):
        """Returns a textual summary of the source physics."""
        on_axis_keV = self._on_axis_energy_J() / (1e3 * E)
        info = "\n\n"
        info += "Non-linear Compton (laser-electron) source:\n"
        info += "  Harmonic order:          %d\n" % self._order_number
        info += "  Electron energy:         %.4g MeV\n" % self._electron_energy_MeV
        info += "  Electron gamma:          %.4g\n" % (self._electron_energy_MeV / MC2)
        info += "  Bunch charge:            %.4g nC\n" % self._electron_charge_nC
        info += "  Relative energy spread (rms):  %.4g\n" % self._electron_energy_spread
        info += "  Laser photon energy:     %.4g eV\n" % self._laser_photon_energy_eV
        info += "  Laser pulse energy:      %.4g J\n" % self._laser_pulse_energy_J
        info += "  Crossing angle:          %.4g rad\n" % self._crossing_angle_rad
        info += "  On-axis X-ray energy:    %.4g keV\n" % on_axis_keV
        info += "  Ray energy window:       [%.4g, %.4g] keV\n" % \
                (self._min_energy_J / (1e3 * E), self._max_energy_J / (1e3 * E))
        info += "  Emittance spread:        %s\n" % bool(self._use_emittance_spread)
        info += "\n\n"
        return info
