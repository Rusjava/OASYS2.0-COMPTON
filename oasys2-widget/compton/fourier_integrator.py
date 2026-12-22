"""
Fused single-pass integrator for the non-linear Fourier harmonics, ported
faithfully from the Java ``FourierHarmonicIntegrator``.

For the phase

    Phi(tau) = s*tau + a1*sin(tau) - a2*cos(tau) + a3*sin(2*tau)

the non-linear cross-section needs the six Fourier coefficients ``f[2]..f[7]``
(the real/imaginary parts of the three integrals of ``cos(tau)*e^{i Phi}``,
``sin(tau)*e^{i Phi}`` and ``cos(2*tau)*e^{i Phi}``).  Each integrand is
2*pi-periodic and analytic, so a uniform trapezoidal rule converges
exponentially, and all six accumulators can be produced from a single pass
over the nodes sharing one evaluation of ``Phi`` and of the trig factors.

The two remaining coefficients ``f[0]`` and ``f[1]`` (the real/imaginary parts
of ``integral e^{i Phi}``) are **not** integrated.  They are derived from the
exact identity obtained by integrating the derivative of a 2*pi-periodic
function by parts::

    0 = integral d(e^{i Phi}) = i * integral Phi'(tau) e^{i Phi} d tau
      with Phi' = s + a1*cos(tau) + a2*sin(tau) + 2*a3*cos(2*tau)
    =>  s*f0 + a1*f1 + a2*f2 + 2*a3*f3 = 0,

i.e. ``f[0] = -(a1*f[2] + a2*f[4] + 2*a3*f[6])/s`` and the analogous imaginary
part for ``f[1]``.  This recurrence is a *necessary condition* for the
downstream direction/time integrals to converge: integrating ``f[0]``/``f[1]``
independently leaves a machine-epsilon inconsistency which the ill-conditioned
on-resonance brilliance integral amplifies catastrophically.

The module also exposes a fixed-node vectorized :func:`integrate_vec` used by
the batched ray sampler, where the adaptive node count is fixed at a value far
above the bandwidth of the default working point (so it reproduces the adaptive
result to machine precision).
"""

import numpy

__all__ = ["integrate", "integrate_adaptive", "integrate_vec",
           "MIN_N", "MAX_N"]

# Smallest number of trapezoidal nodes used by the adaptive scheme.
MIN_N = 16

# Safety cap on the number of trapezoidal nodes.
MAX_N = 1 << 20

# Cached node basis per quadrature size: (sin_tau, cos_tau, sin_2tau, cos_2tau)
# for tau_j = -pi + (2*pi/n)*j, j = 0..n-1.  These depend only on n, not on the
# coefficients, so they are computed once and reused.
_BASIS_CACHE = {}


def _node_basis(n):
    basis = _BASIS_CACHE.get(n)
    if basis is not None:
        return basis
    step = 2.0 * numpy.pi / n
    tau = -numpy.pi + step * numpy.arange(n)
    st = numpy.sin(tau)
    ct = numpy.cos(tau)
    s2 = 2.0 * st * ct
    c2 = ct * ct - st * st
    basis = (st, ct, s2, c2)
    _BASIS_CACHE[n] = basis
    return basis


def integrate(s, a1, a2, a3, n):
    """Integrate the six harmonics with a fixed number of trapezoidal nodes and
    derive ``f[0]``/``f[1]`` from the recurrence identity.

    Returns an array ``[f0, f1, f2, f3, f4, f5, f6, f7]``.
    """
    if n < 1:
        raise ValueError("n must be positive")
    st, ct, s2, c2 = _node_basis(n)
    step = 2.0 * numpy.pi / n
    tau = -numpy.pi + step * numpy.arange(n)
    ph = s * tau + a1 * st - a2 * ct + a3 * s2
    cp = numpy.cos(ph)
    sp = numpy.sin(ph)
    inv = 1.0 / n
    out = numpy.zeros(8)
    out[2] = (ct * cp).sum() * inv
    out[3] = (ct * sp).sum() * inv
    out[4] = (st * cp).sum() * inv
    out[5] = (st * sp).sum() * inv
    out[6] = (c2 * cp).sum() * inv
    out[7] = (c2 * sp).sum() * inv
    # f0/f1 from the recurrence identity s*f0 + a1*f1 + a2*f2 + 2*a3*f3 = 0.
    out[0] = -(a1 * out[2] + a2 * out[4] + 2.0 * a3 * out[6]) / s
    out[1] = -(a1 * out[3] + a2 * out[5] + 2.0 * a3 * out[7]) / s
    return out


def _norm(f):
    return float(numpy.max(numpy.abs(f)))


def _error(a, b):
    return float(numpy.max(numpy.abs(a - b)))


def integrate_adaptive(s, a1, a2, a3, rel_accuracy):
    """Integrate with adaptive doubling until the requested relative accuracy
    is reached (Richardson-style error estimate from successive doublings)."""
    n = MIN_N
    coarse = integrate(s, a1, a2, a3, n)
    while n < MAX_N:
        n <<= 1
        fine = integrate(s, a1, a2, a3, n)
        err = _error(coarse, fine)
        if err <= rel_accuracy * _norm(fine) or err < 1e-15:
            return fine
        coarse = fine
    return coarse


def integrate_vec(s, a1, a2, a3, n):
    """Vectorized fixed-node :func:`integrate` for batched coefficients.

    ``s`` is a scalar harmonic order; ``a1``/``a2``/``a3`` are (B,) arrays (or
    scalars, promoted to a single sample).  Returns a (B, 8) array.
    """
    a1 = numpy.asarray(a1, dtype=float)
    a2 = numpy.asarray(a2, dtype=float)
    a3 = numpy.asarray(a3, dtype=float)
    if a1.ndim == 0:
        a1 = a1.reshape(1)
        a2 = a2.reshape(1)
        a3 = a3.reshape(1)
    b = a1.shape[0]
    st, ct, s2, c2 = _node_basis(n)
    step = 2.0 * numpy.pi / n
    tau = -numpy.pi + step * numpy.arange(n)
    ph = s * tau[None, :] + a1[:, None] * st[None, :] - a2[:, None] * ct[None, :] \
        + a3[:, None] * s2[None, :]
    cp = numpy.cos(ph)
    sp = numpy.sin(ph)
    inv = 1.0 / n
    out = numpy.zeros((b, 8))
    out[:, 2] = (ct[None, :] * cp).sum(axis=1) * inv
    out[:, 3] = (ct[None, :] * sp).sum(axis=1) * inv
    out[:, 4] = (st[None, :] * cp).sum(axis=1) * inv
    out[:, 5] = (st[None, :] * sp).sum(axis=1) * inv
    out[:, 6] = (c2[None, :] * cp).sum(axis=1) * inv
    out[:, 7] = (c2[None, :] * sp).sum(axis=1) * inv
    out[:, 0] = -(a1 * out[:, 2] + a2 * out[:, 4] + 2.0 * a3 * out[:, 6]) / s
    out[:, 1] = -(a1 * out[:, 3] + a2 * out[:, 5] + 2.0 * a3 * out[:, 7]) / s
    return out
