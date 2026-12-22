"""
Polarization convention tests.

Validates that the Stokes -> Jones mapping in ``ThompsonSource.get_polarization``
reproduces the input Stokes parameters under the SHADOW4 convention
(S1 = |Es|^2 - |Ep|^2, S2 = -2 Re(Es Ep*), S3 = 2 Im(Es Ep*)), which accounts
for SHADOW4's left-handed basis (u_s, u_p, v) and its S2 sign change relative to
SHADOW3.

Run directly with ``python tests/test_polarization.py`` (no shadow4 needed).
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from compton import ElectronBunch, LaserPulse, ThompsonSource


def _shadow4_stokes(a1, a2, p1, p2):
    """Stokes parameters of a Jones vector under the SHADOW4 convention."""
    Es = a1 * numpy.exp(1j * p1)
    Ep = a2 * numpy.exp(1j * p2)
    S1 = a1 * a1 - a2 * a2
    S2 = -2 * numpy.real(Es * numpy.conj(Ep))
    S3 = 2 * numpy.imag(Es * numpy.conj(Ep))
    return numpy.array([S1, S2, S3])


def test_get_polarization_roundtrip():
    ts = ThompsonSource(LaserPulse(), ElectronBunch(), seed=123)
    cases = [
        (1.0, 0.0, 0.0),    # linear horizontal
        (-1.0, 0.0, 0.0),   # linear vertical
        (0.0, 1.0, 0.0),    # linear +45 deg
        (0.0, -1.0, 0.0),   # linear -45 deg
        (0.0, 0.0, 1.0),    # right/left circular
        (0.0, 0.0, -1.0),   # opposite circular
        (0.6, 0.0, 0.8),    # elliptical
    ]
    for ksi in cases:
        s = numpy.zeros(3)
        n = 2000
        for _ in range(n):
            pol = ts.get_polarization(list(ksi))
            s += _shadow4_stokes(pol[0], pol[1], pol[2], pol[3])
        s /= n
        err = numpy.abs(s - numpy.array(ksi)).max()
        assert err < 0.02, "roundtrip error %g for ksi=%s" % (err, ksi)


def test_ray_efield_orthogonality_and_handedness():
    ts = ThompsonSource(LaserPulse(), ElectronBunch(), seed=7)
    n_axis = numpy.array([0.0, 0.0, 1.0])
    e_res = ts.direction_energy(n_axis, n_axis)
    ts.set_ray_ranges(0.0005, 0.0005, 0.99 * e_res, 1.01 * e_res)
    rays = ts.get_rays(500)
    v = rays[:, 3:6]
    Es = rays[:, 6:9]
    Ep = rays[:, 15:18]
    # E-fields perpendicular to the direction and to each other.
    assert numpy.abs(numpy.sum(Es * v, axis=1)).max() < 1e-12
    assert numpy.abs(numpy.sum(Ep * v, axis=1)).max() < 1e-12
    assert numpy.abs(numpy.sum(Es * Ep, axis=1)).max() < 1e-12
    # SHADOW4 handedness: u_p = u_s x v  =>  Ep is parallel to Es x v.
    # Skip degenerate rays (purely s- or p-polarized, so one E-field component
    # vanishes and the handedness is undefined). These occur at the on-axis
    # energy where the scattered radiation is exactly linearly polarized.
    norm_Ep = numpy.linalg.norm(Ep, axis=1)
    norm_Es = numpy.linalg.norm(Es, axis=1)
    good = (norm_Ep > 1e-9) & (norm_Es > 1e-9)
    assert good.sum() > 0, "all rays are degenerate"
    Ep_unit = Ep[good] / norm_Ep[good, None]
    Esxv = numpy.cross(Es[good], v[good])
    Esxv_unit = Esxv / numpy.linalg.norm(Esxv, axis=1, keepdims=True)
    dot = numpy.sum(Ep_unit * Esxv_unit, axis=1)
    assert numpy.all(dot > 0.99), "Ep is not parallel to Es x v"


if __name__ == "__main__":
    test_get_polarization_roundtrip()
    test_ray_efield_orthogonality_and_handedness()
    print("OK: polarization convention tests passed")
