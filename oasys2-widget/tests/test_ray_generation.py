"""
Sanity tests for the vectorized ray generation and the physical constants.

Run directly with ``python tests/test_ray_generation.py`` (no pytest needed).
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from compton import ElectronBunch, LaserPulse, ThompsonSource, E, MC2, HC


def test_constants():
    assert abs(E - 1.602176634e-19) < 1e-30
    assert abs(MC2 - 0.5109989461) < 1e-12
    assert abs(HC - 3.1615267734966924e-26) < 1e-38
    assert abs(ThompsonSource.SIGMA_T - 6.65e-29) < 1e-38


def test_defaults_match_java():
    eb = ElectronBunch()
    lp = LaserPulse()
    assert abs(eb.gamma - 50 / MC2) < 1e-12
    assert abs(eb.delgamma - 1.25e-3) < 1e-15
    assert abs(eb.length - 0.0015) < 1e-15
    assert abs(eb.epsx - 5e-7) < 1e-20
    assert abs(eb.betax - 0.02) < 1e-15
    assert abs(lp.photonenergy - 1.204 * E) < 1e-30
    assert abs(lp.length - 1.5e-3) < 1e-15
    assert abs(lp.rlength - 0.35e-3) < 1e-18
    assert abs(lp.fq - 1000.0) < 1e-12
    assert abs(lp.direction[1] - numpy.sin(0.052)) < 1e-15
    assert abs(lp.direction[2] - numpy.cos(0.052)) < 1e-15
    assert lp.get_polarization() == [1.0, 0.0, 0.0]


def test_ray_generation_ranges():
    source = ThompsonSource(LaserPulse(), ElectronBunch(), seed=42)
    n_axis = numpy.array([0.0, 0.0, 1.0])
    e_res = source.direction_energy(n_axis, n_axis)
    # Tight energy window around the resonance so generation is fast.
    source.set_ray_ranges(0.0005, 0.0005, 0.99 * e_res, 1.01 * e_res)
    source.set_e_spread(False)

    nrays = 200
    rays = source.get_rays(nrays)
    assert rays.shape == (nrays, 18)

    # Direction cosines must be normalized.
    assert numpy.abs(numpy.linalg.norm(rays[:, 3:6], axis=1) - 1.0).max() < 1e-12
    # Energies within the requested window.
    assert rays[:, 10].min() >= 0.99 * e_res - 1e-9
    assert rays[:, 10].max() <= 1.01 * e_res + 1e-9
    # Good-ray flag.
    assert numpy.all(rays[:, 9] == 1.0)
    # Positions within the ±2*width box.
    assert numpy.abs(rays[:, 0]).max() < 1e-3
    assert numpy.abs(rays[:, 1]).max() < 1e-2
    assert numpy.abs(rays[:, 2]).max() < 1e-3


def test_geometric_factor_bounds():
    source = ThompsonSource(LaserPulse(), ElectronBunch(), seed=7)
    assert 0.0 < source.get_geometric_factor() <= 1.0
    assert 0.0 < source.get_approx_geometric_factor() <= 1.0


def test_importance_sampler_energy_distribution():
    """The importance-sampled rays must reproduce the spectral density.

    The scattered spectrum is a Gaussian in the electron gamma with rms relative
    width ``delgamma``, i.e. an energy width ~2*delgamma*E0 (broadened a
    little by the finite angular box). Check the mean and standard deviation of
    the generated ray energies against that expectation.
    """
    source = ThompsonSource(LaserPulse(), ElectronBunch(), seed=42)
    n_axis = numpy.array([0.0, 0.0, 1.0])
    e_res = source.direction_energy(n_axis, n_axis)
    source.set_ray_ranges(0.0005, 0.0005, 0.9 * e_res, 1.1 * e_res)
    source.set_e_spread(False)

    rays = source.get_rays(30000)
    ekev = rays[:, 10] / (1e3 * E)
    e0_keV = e_res / (1e3 * E)
    expected_std = 2.0 * source.eb.delgamma * e0_keV

    # mean within ~0.3% of the on-axis energy (slightly lower from the angular box)
    assert abs(ekev.mean() - e0_keV) < 0.005 * e0_keV
    # std within ~25% of the expected spectral width (angular box broadens it)
    assert abs(ekev.std() - expected_std) < 0.30 * expected_std


def test_emittance_spread_has_effect():
    """The 'Emittance spread' switch must change the ray distribution.

    Enabling it samples the electron transverse momentum (which broadens and
    slightly shifts the scattered spectrum), so the ray-energy spread must be
    measurably wider than with the switch off.
    """
    def energy_std(spread, seed=1):
        source = ThompsonSource(LaserPulse(), ElectronBunch(), seed=seed)
        n_axis = numpy.array([0.0, 0.0, 1.0])
        e_res = source.direction_energy(n_axis, n_axis)
        source.set_ray_ranges(0.0005, 0.0005, 0.9 * e_res, 1.1 * e_res)
        source.set_e_spread(spread)
        return (source.get_rays(20000)[:, 10] / (1e3 * E)).std()

    std_off = energy_std(False)
    std_on = energy_std(True)
    # enabling the spread must widen the spectrum by at least ~5%.
    assert std_on > 1.05 * std_off, "Emittance spread has no effect (off=%g on=%g)" % (std_off, std_on)


if __name__ == "__main__":
    test_constants()
    test_defaults_match_java()
    test_ray_generation_ranges()
    test_geometric_factor_bounds()
    test_importance_sampler_energy_distribution()
    test_emittance_spread_has_effect()
    print("OK: ray-generation sanity tests passed")
