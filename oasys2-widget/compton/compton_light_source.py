"""
Compton (laser-electron Thomson) source for OASYS 2.0 / shadow4.

Implements :class:`ComptonLightSource`, a :class:`S4LightSourceBase` that wraps
the :mod:`compton.physics` engine and emits a shadow4 ``S4Beam`` using the
built-in HDF5 writer (``S4Beam.write_h5``), not the legacy Java ``ShadowFiles``
class.
"""

import numpy

from shadow4.beam.s4_beam import S4Beam
from shadow4.sources.s4_light_source_base import S4LightSourceBase

from .electron_bunch import ElectronBunch, E, MC2
from .laser_pulse import LaserPulse, HC
from .physics import ThompsonSource

__all__ = ["ComptonLightSource"]


class ComptonLightSource(S4LightSourceBase):
    """
    Laser-electron Compton (Thomson) X-ray source.

    Parameters
    ----------
    name : str, optional
        Source name.
    nrays : int, optional
        Number of rays to generate.
    seed : int, optional
        Monte-Carlo seed (0 = random).
    electron_energy_MeV : float, optional
        Electron beam kinetic energy in MeV.
    electron_charge_nC : float, optional
        Electron bunch charge in nC.
    electron_energy_spread : float, optional
        rms relative electron beam energy spread (dimensionless, e.g. 1.25e-3).
    electron_length_m : float, optional
        Electron bunch semi-length in m.
    emittance_x, emittance_y : float, optional
        Transverse rms normalized emittances in m*rad.
    betax, betay : float, optional
        Beta functions in m.
    laser_photon_energy_eV : float, optional
        Laser photon energy in eV.
    laser_pulse_energy_J : float, optional
        Laser pulse energy in J.
    laser_length_m : float, optional
        Laser pulse semi-length in m.
    laser_rayleigh_m : float, optional
        Laser pulse Rayleigh length in m.
    laser_repetition_rate : float, optional
        Laser pulse repetition rate in Hz.
    crossing_angle_rad : float, optional
        Crossing angle between the laser and electron beams in rad.
    laser_polarization : tuple, optional
        Laser Stokes parameters (ksi1, ksi2, ksi3).
    ray_x_angle_range, ray_y_angle_range : float, optional
        Ray angular half-range (horizontal/vertical) in rad.
    min_energy_J, max_energy_J : float, optional
        Ray energy window in J. Defaults to +/-10% of the on-axis scattered
        energy so the rejection sampler is efficient out of the box.
    use_emittance_spread : bool, optional
        Account for the transverse electron momentum spread.
    use_monte_carlo : bool, optional
        Use Monte-Carlo (vs deterministic) emittance averaging.
    use_compton : bool, optional
        Use Compton (vs pure Thomson) cross-sections.
    precision : float, optional
        Relative precision of the deterministic integration.
    np_geometric_factor : int, optional
        Number of points for the geometric-factor Monte-Carlo integration.
    np_emittance : int, optional
        Number of points for the emittance Monte-Carlo integration.
    polarization : tuple or None, optional
        Pre-specified ray Stokes parameters, or None to use the natural one.
    """

    def __init__(self, name="Compton Source", nrays=5000, seed=1234567,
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
                 use_emittance_spread=False,
                 use_monte_carlo=True,
                 use_compton=True,
                 precision=0.001,
                 np_geometric_factor=50000,
                 np_emittance=30000,
                 polarization=None):

        super().__init__(name=name, nrays=nrays, seed=seed)

        self._electron_energy_MeV = electron_energy_MeV
        self._electron_charge_nC = electron_charge_nC
        self._electron_energy_spread = electron_energy_spread
        self._electron_length_m = electron_length_m
        self._emittance_x = emittance_x
        self._emittance_y = emittance_y
        self._betax = betax
        self._betay = betay

        self._laser_photon_energy_eV = laser_photon_energy_eV
        self._laser_pulse_energy_J = laser_pulse_energy_J
        self._laser_length_m = laser_length_m
        self._laser_rayleigh_m = laser_rayleigh_m
        self._laser_repetition_rate = laser_repetition_rate
        self._crossing_angle_rad = crossing_angle_rad
        self._laser_polarization = list(laser_polarization)

        self._ray_x_angle_range = ray_x_angle_range
        self._ray_y_angle_range = ray_y_angle_range

        # Default the energy window around the on-axis scattered energy so the
        # rejection sampler remains efficient for the default configuration.
        on_axis = self._on_axis_energy_J()
        self._min_energy_J = min_energy_J if min_energy_J is not None else 0.9 * on_axis
        self._max_energy_J = max_energy_J if max_energy_J is not None else 1.1 * on_axis

        self._use_emittance_spread = use_emittance_spread
        self._use_monte_carlo = use_monte_carlo
        self._use_compton = use_compton
        self._precision = precision
        self._np_geometric_factor = int(np_geometric_factor)
        self._np_emittance = int(np_emittance)
        self._polarization = polarization

        self._set_support_text([
            ("name", "Name", ""),
            ("nrays", "Number of rays to be generated", ""),
            ("seed", "Seed for the Monte-Carlo generator", ""),
            ("electron_energy_MeV", "Electron beam energy", "MeV"),
            ("electron_charge_nC", "Electron bunch charge", "nC"),
            ("electron_energy_spread", "Relative electron beam energy spread (rms)", ""),
            ("electron_length_m", "Electron bunch semi-length", "m"),
            ("emittance_x", "Horizontal rms normalized emittance", "m*rad"),
            ("emittance_y", "Vertical rms normalized emittance", "m*rad"),
            ("betax", "Horizontal beta function", "m"),
            ("betay", "Vertical beta function", "m"),
            ("laser_photon_energy_eV", "Laser photon energy", "eV"),
            ("laser_pulse_energy_J", "Laser pulse energy", "J"),
            ("laser_length_m", "Laser pulse semi-length", "m"),
            ("laser_rayleigh_m", "Laser pulse Rayleigh length", "m"),
            ("laser_repetition_rate", "Laser pulse repetition rate", "Hz"),
            ("crossing_angle_rad", "Laser-electron crossing angle", "rad"),
            ("ray_x_angle_range", "Horizontal ray angular range", "rad"),
            ("ray_y_angle_range", "Vertical ray angular range", "rad"),
            ("min_energy_J", "Minimum ray energy", "J"),
            ("max_energy_J", "Maximum ray energy", "J"),
            ("use_emittance_spread", "Account for the emittance spread", ""),
            ("use_monte_carlo", "Monte-Carlo emittance averaging", ""),
            ("use_compton", "Compton cross-sections", ""),
            ("precision", "Deterministic integration precision", ""),
            ("np_geometric_factor", "Geometric-factor Monte-Carlo points", ""),
            ("np_emittance", "Emittance Monte-Carlo points", ""),
        ])

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #

    def _on_axis_energy_J(self):
        """Scattered photon energy on-axis (n = v = electron direction), in J."""
        gamma = self._electron_energy_MeV / MC2
        mv = numpy.sqrt(1.0 - 1.0 / gamma / gamma)
        photonenergy = self._laser_photon_energy_eV * E
        # csphi = v . laser_direction with v=(0,0,1) and laser=(0,sin,cos).
        csphi = numpy.cos(self._crossing_angle_rad)
        cs = 1.0  # on-axis observation
        denom = 1.0 - cs * mv + photonenergy / (MC2 * E * 1e6) / gamma * (1.0 + cs)
        return float((1.0 + csphi * mv) * photonenergy / denom)

    def _build_electron_bunch(self):
        return ElectronBunch(gamma=self._electron_energy_MeV / MC2,
                             number=self._electron_charge_nC * 1e-9 / E,
                             delgamma=self._electron_energy_spread,
                             length=self._electron_length_m,
                             epsx=self._emittance_x,
                             epsy=self._emittance_y,
                             betax=self._betax,
                             betay=self._betay)

    def _build_laser_pulse(self):
        direction = numpy.array([0.0,
                                 numpy.sin(self._crossing_angle_rad),
                                 numpy.cos(self._crossing_angle_rad)])
        return LaserPulse(photonenergy=self._laser_photon_energy_eV * E,
                          pulse_energy=self._laser_pulse_energy_J,
                          length=self._laser_length_m,
                          rlength=self._laser_rayleigh_m,
                          fq=self._laser_repetition_rate,
                          polarization=tuple(self._laser_polarization),
                          direction=direction)

    # ------------------------------------------------------------------ #
    # shadow4 interface                                                   #
    # ------------------------------------------------------------------ #

    def calculate_rays(self):
        """
        Returns a numpy array ``(nrays, 18)`` with the sampled rays in shadow4
        conventions (positions in cm, wavenumber in cm^-1).
        """
        seed = self.get_seed()
        if seed == 0:
            seed = None  # random

        ts = ThompsonSource(self._build_laser_pulse(), self._build_electron_bunch(), seed=seed)
        ts.set_ray_ranges(self._ray_x_angle_range, self._ray_y_angle_range,
                          self._min_energy_J, self._max_energy_J)
        ts.set_e_spread(self._use_emittance_spread)
        ts.set_is_monte_carlo(self._use_monte_carlo)
        ts.set_is_compton(self._use_compton)
        ts.set_precision(self._precision)
        ts.set_np_geometric_factor(self._np_geometric_factor)
        ts.set_np_emittance(self._np_emittance)
        if self._polarization is not None:
            ts.set_polarization(self._polarization)

        rays = ts.get_rays(self.get_nrays())

        # Convert to shadow4 units.
        rays[:, 0:3] *= 1e2               # positions: m -> cm
        rays[:, 10] *= 1e-2 / HC          # energy [J] -> wavenumber [cm^-1]
        rays[:, 11] = numpy.arange(rays.shape[0]) + 1  # ray index

        return rays

    def calculate_beam(self):
        """
        Returns the sampled beam as an :class:`S4Beam`.
        """
        return S4Beam.initialize_from_array(self.calculate_rays())

    def get_beam(self):
        return self.calculate_beam()

    def to_python_code(self):
        """
        Returns a Python script reproducing this source.
        """
        txt = "\n#\n#\n#"
        txt += "\nfrom compton.compton_light_source import ComptonLightSource"
        txt += "\nlight_source = ComptonLightSource(name='%s', nrays=%d, seed=%d," % \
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
        txt += "\n    use_emittance_spread=%r," % self._use_emittance_spread
        txt += "\n    use_monte_carlo=%r," % self._use_monte_carlo
        txt += "\n    use_compton=%r," % self._use_compton
        txt += "\n    precision=%g," % self._precision
        txt += "\n    np_geometric_factor=%d, np_emittance=%d)" % (self._np_geometric_factor, self._np_emittance)
        txt += "\nbeam = light_source.get_beam()"
        return txt

    def get_info(self):
        """
        Returns a textual summary of the source physics.
        """
        on_axis_keV = self._on_axis_energy_J() / (1e3 * E)
        info = "\n\n"
        info += "Compton (laser-electron) source:\n"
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
        info += "  Compton cross-sections:  %s\n" % bool(self._use_compton)
        info += "\n\n"
        return info


if __name__ == "__main__":
    a = ComptonLightSource(nrays=100, seed=1234567)
    print(a.info())
    beam = a.get_beam()
    print("rays shape:", beam.get_rays().shape)
