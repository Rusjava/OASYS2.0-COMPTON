# OASYS 2.0 Compton Sources

Laser-electron Compton (Thomson) X-ray source widgets for
[OASYS 2.0](https://github.com/oasys-kit/oasys2), backed by
[shadow4](https://github.com/oasys-kit/shadow4): a linear (single-harmonic)
**Compton Source** and a non-linear (multi-harmonic) **Compton Source
(non-linear)**.

The linear physics is a Python port of the Java `ThomsonSource` application
(`ThompsonSource.java`, `ElectronBunch.java`, `LaserPulse.java`,
`AdaptiveLegendreGaussIntegrator.java`); the non-linear physics ports the Java
`NonLinearThomsonSource` and `FourierHarmonicIntegrator`. The physics is a
faithful transcription of the Java implementation, using

* `numpy` in place of EJML `SimpleMatrix`,
* `scipy.stats.qmc.Sobol` in place of `SobolSequenceGenerator`,
* `scipy.special.erfinv` in place of `Erf.erfInv`,
* a hand-ported adaptive 15-point Gauss-Legendre integrator,
* optional `numba` JIT compilation of the faithful single-ray sampler.

The Monte-Carlo source uses a seeded `numpy.random.Generator` (instead of the
unseeded Java `ThreadLocalRandom`), so the rays are statistically, not
bitwise, equivalent to the Java output.

## Layout

```
compton/                         physics engine (pure numpy/scipy, no shadow4)
  electron_bunch.py              ElectronBunch (SI units)
  laser_pulse.py                 LaserPulse (SI units)
  integrator.py                  AdaptiveLegendreGaussIntegrator
  physics.py                     ThompsonSource (flux, Stokes, ray generation)
  compton_light_source.py        ComptonLightSource(S4LightSourceBase)
  fourier_integrator.py          FourierHarmonicIntegrator (non-linear harmonics)
  nonlinear_physics.py           NonLinearThompsonSource (harmonic order >= 1)
  nonlinear_light_source.py      NonLinearComptonLightSource(S4LightSourceBase)
orangecontrib/compton/widgets/   the OASYS 2.0 widgets
  ow_compton.py                  OWCompton ("Compton Source", linear)
  ow_compton_nonlinear.py        OWComptonNonLinear ("Compton Source (non-linear)")
tests/                           standalone regression tests
```

## Installation

Requires an OASYS 2.0 environment (Python 3.14, `oasys2`, `shadow4`,
`oasys2-shadow4`). Install from PyPI:

```bash
pip install oasys2-compton
```

or, for development, from a checkout:

```bash
pip install -e .
```

The widgets then appear in the OASYS 2.0 canvas toolbox under
**Compton ⏵ Sources**.

> **Python 3.14 / numpy caveat.** As of `oasys2` 0.0.64, the `oasys2`
> dependency pins `numpy==2.2.6`, which has no Python 3.14 wheels. A plain
> `pip install oasys2-compton` on Python 3.14 may therefore not resolve to a
> supported installation; Python 3.11–3.13 should resolve. This is an upstream
> `oasys2` constraint, not something `oasys2-compton` controls.

> **numpy version note.** numpy 2.0–2.2 has a "temporary elision" bug on
> Python 3.14 (numpy issue [#30435](https://github.com/numpy/numpy/issues/30435))
> that silently mutates large temporaries in place (corrupting the vectorized
> kernels) and also breaks `numpy.histogram(..., weights=...)` (so shadow4's
> beam plots fail with "operands could not be broadcast together"). The ray
> sampler works around the elision bug by keeping its batch small, but the
> histogram bug cannot be worked around, so **upgrade to numpy >= 2.3.0**,
> where both are fixed.

## Usage

Both widgets share the same General, Electron Beam, Laser and Ray Generation
tabs.

**Compton Source** (linear)

1. Drag the **Compton Source** widget onto the canvas.
2. Set the electron-bunch and laser-pulse parameters (General, Electron Beam,
   Laser tabs).
3. In the Ray Generation tab, set the photon-energy window around the on-axis
   scattered energy (the source is a peaked, quasi-monochromatic emitter, so
   the rejection sampler is only efficient inside a narrow window).
4. Click **Run Shadow4/Source**.

**Compton Source (non-linear)**

1. Drag the **Compton Source (non-linear)** widget onto the canvas.
2. Set the electron-bunch and laser-pulse parameters (Electron Beam and Laser
   tabs).
3. In the General tab, set the **Harmonic order number** (1 = fundamental,
   2 = second harmonic, 3 = third harmonic, …). Compton recoil is always
   included (there is no "Compton cross-sections" toggle).
4. In the Ray Generation tab, set the photon-energy window around the
   *harmonic* on-axis energy. For the default 50 MeV / 1.204 eV source the
   on-axis energies are about 45.9 keV (order 1), 91.8 keV (order 2) and
   137.7 keV (order 3); e.g. 88–96 keV works for order 2 and 134–142 keV for
   order 3. A window far from the resonance makes generation very slow or
   empty.
5. Click **Run Shadow4/Source**.

The output is a `ShadowData` carrying an `S4Beam`; connect it to a
**Shadow4 File Writer** widget to write HDF5 rays (`S4Beam.write_h5`), or to any
shadow4 optical element.

## Conventions

* **Emittance** — the X-/Y-emittance fields specify the **rms normalized
  emittance** (σ² = εβ/γ), in m·rad.
* **Energy spread** — the "relative energy spread" field specifies the **rms
  relative energy spread** (σ_γ/γ).
* **Width** — a Gaussian transverse "width" (laser pulse or electron bunch)
  denotes the 1/e intensity (density) radius, i.e. √2 × the rms σ, so the
  transverse profile is exp(−r²/w²).

## Notes

* Ray generation uses a vectorized importance sampler (positions from the
  volume-flux Gaussian, energies from the spectral Gaussian, electron angles
  from their Gaussian), so it runs at ~10^5 rays/s — orders of magnitude faster
  than the naive box rejection in the Java app.
* `ThompsonSource.get_ray_numba()` is an optional numba-JIT faithful
  *uniform-rejection* sampler (~10^3 rays/s) that mirrors the Java `getRay()`
  exactly; it is used in the tests to cross-check the importance sampler
  against the exact target distribution.
* The port was verified against the Java `ThompsonSource.getRay()` output: the
  ray-energy mean, standard deviation and histogram agree with the Java
  reference to within the statistical noise of a few thousand rays (mean
  < 0.01%, std ~ 1%).
* The default electron energy (50 MeV) and laser photon energy (1.204 eV)
  produce an on-axis X-ray energy of about 46 keV; adjust the photon-energy
  window in the Ray Generation tab if you change these.
* The non-linear model carries the position-dependent laser intensity `I(r)`
  through every spectral quantity, so the spectrum is not separable from the
  spatial overlap. Its ray generation uses a vectorized Fourier integrator
  (`compton/fourier_integrator.py`, with the recurrence identity for the
  zero-order harmonics) combined with a longitudinal time integral.

## License

GPL-3.0-or-later (same as the original Java sources).

The widgets were created with AI assistance (OpenCode and DeepSeek models).
