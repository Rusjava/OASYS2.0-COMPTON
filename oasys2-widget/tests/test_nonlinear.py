"""
Regression tests for the non-linear (multi-harmonic) Thomson/Compton physics,
ported from ``FourierHarmonicIntegratorTest`` and validated against the Java
reference numbers in ``docs/model-fidelity.md``.

Run directly with ``python tests/test_nonlinear.py`` (no pytest needed).
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from compton import ElectronBunch, LaserPulse, NonLinearThompsonSource
from compton.electron_bunch import E
from compton import fourier_integrator
from scipy.special import jv


def test_fourier_integrator_bessel():
    """For a2 = a3 = 0, f0 = (-1)^s J_s(a1) (closed Bessel form)."""
    for s in (1, 2, 3):
        for a1 in (0.1, 0.7, 1.0, 3.0):
            f = fourier_integrator.integrate_adaptive(s, a1, 0.0, 0.0, 1e-10)
            expected = (-1.0) ** s * jv(s, a1)
            assert abs(f[0] - expected) < 1e-11, \
                "Re f0 mismatch for s=%d a1=%g: %.12e vs %.12e" % (s, a1, f[0], expected)
            assert abs(f[1]) < 1e-11, "Im f0 should vanish for a2=a3=0"


def test_fourier_recurrence_identity():
    """s*f0 + a1*f2 + a2*f4 + 2*a3*f6 = 0 (and imaginary counterpart) exactly."""
    s, a1, a2, a3 = 3, 0.3, 0.25, 0.05
    f = fourier_integrator.integrate_adaptive(s, a1, a2, a3, 1e-12)
    rr = s * f[0] + a1 * f[2] + a2 * f[4] + 2.0 * a3 * f[6]
    ri = s * f[1] + a1 * f[3] + a2 * f[5] + 2.0 * a3 * f[7]
    assert abs(rr) < 1e-12, "real recurrence residual %.2e" % rr
    assert abs(ri) < 1e-12, "imag recurrence residual %.2e" % ri


def test_fourier_adaptive_matches_fixed():
    s, a1, a2, a3 = 4, 0.5, 0.3, 0.1
    f = fourier_integrator.integrate_adaptive(s, a1, a2, a3, 1e-10)
    fine = fourier_integrator.integrate(s, a1, a2, a3, 1 << 18)
    for i in range(8):
        assert abs(fine[i] - f[i]) < 1e-9, "component %d" % i


def _new_source(order):
    return NonLinearThompsonSource(LaserPulse(), ElectronBunch(),
                                   seed=1234567, order_number=order)


def test_critical_intensity():
    src = _new_source(1)
    expected = 1.29e22
    assert abs(src.gets_intensity() - expected) < 0.01 * expected, \
        "sIntensity %.4e != 1.29e22" % src.gets_intensity()


def test_harmonic_energies():
    n = numpy.array([0.0, 0.0, 1.0])
    v = numpy.array([0.0, 0.0, 1.0])
    expected = {1: 45.9, 2: 91.8, 3: 137.7}
    for order, kev in expected.items():
        src = _new_source(order)
        e = src.direction_energy(n, v) / 1e3 / E
        assert abs(e - kev) < 0.5, "order %d energy %.3f keV != %.1f" % (order, e, kev)


def test_order2_flux_peak():
    """Order-2 angular-flux peak ~ 7.73e11 photons/sr/s (matches Java to 0.03%)."""
    src = _new_source(2)
    v = numpy.array([0.0, 0.0, 1.0])
    peak = 0.0
    for thx in numpy.linspace(-0.015, 0.015, 151):
        for thy in numpy.linspace(-0.015, 0.015, 151):
            n = numpy.array([thx, thy, numpy.sqrt(1 - thx * thx - thy * thy)])
            f = src.direction_flux(n, v)
            if f > peak:
                peak = f
    expected = 7.73e11
    assert abs(peak - expected) < 0.05 * expected, \
        "order-2 flux peak %.4e != 7.73e11" % peak


def _peak_brilliance(src, n, v, e0):
    """Peak on-axis brilliance over energy, scanning around the resonance."""
    peak = 0.0
    for frac in numpy.linspace(0.995, 1.008, 40):
        e = e0 * frac
        b = src.direction_frequency_brilliance_no_spread(numpy.zeros(3), n, v, e)
        if b > peak:
            peak = b
    return peak


def test_brilliance_old_convention_matches_reference():
    """The Java reference '5.13e25 at 46 keV' (fourier-integration-plan.md) was
    computed *before* the energy-spread convention correction: delgamma was
    treated as the 1/e width, so gammaDistribution had no sqrt(2).  Reproducing
    that old convention recovers 5.13e25 to ~0.03%, confirming both the
    non-linear brilliance path (time + direction integrals) and the convention
    relationship.  Under the current (rms-relative) convention the same peak is
    ~3.7e25."""
    src = _new_source(1)
    n = numpy.array([0.0, 0.0, 1.0])
    v = numpy.array([0.0, 0.0, 1.0])
    e0 = src.direction_energy(n, v)

    # Current (rms-relative) convention.
    b_new = _peak_brilliance(src, n, v, e0)
    assert numpy.isfinite(b_new) and b_new > 1e24

    # Old convention: no sqrt(2) in gamma_distribution.
    eb = src.eb
    g0, dg = eb.gamma, eb.delgamma

    def old_gamma_distribution(g):
        g = numpy.asarray(g, dtype=float)
        return 1.0 / dg / g0 / numpy.sqrt(numpy.pi) \
            * numpy.exp(-((g - g0) / dg / g0) ** 2)

    src.eb.gamma_distribution = old_gamma_distribution
    b_old = _peak_brilliance(src, n, v, e0)

    assert abs(b_old - 5.13e25) < 0.01 * 5.13e25, \
        "old-convention peak brilliance %.4e != 5.13e25" % b_old


def test_volume_polarization_matches_scalar():
    """The vectorized batched volume-polarization agrees with the scalar path."""
    src = _new_source(1)
    n = numpy.array([0.0, 0.0, 1.0])
    v = numpy.array([0.0, 0.0, 1.0])
    e = src.direction_energy(n, v)
    r = numpy.array([0.0, 0.0, 0.0])
    scalar = src.direction_frequency_volume_polarization_no_spread(r, n, v, e)
    vec = src._volume_polarization_vec(r[None, :], n[None, :], v[None, :], numpy.array([e]))
    assert scalar[0] > 0, "scalar volume polarization intensity should be positive"
    assert abs(vec[0, 0] - scalar[0]) < 0.05 * scalar[0], \
        "vec %.4e vs scalar %.4e" % (vec[0, 0], scalar[0])


if __name__ == "__main__":
    test_fourier_integrator_bessel()
    test_fourier_recurrence_identity()
    test_fourier_adaptive_matches_fixed()
    test_critical_intensity()
    test_harmonic_energies()
    test_order2_flux_peak()
    test_brilliance_old_convention_matches_reference()
    test_volume_polarization_matches_scalar()
    print("OK: non-linear physics regression tests passed")
