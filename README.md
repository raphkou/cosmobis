# cosmobis

[![tests](https://github.com/raphkou/cosmobis/actions/workflows/tests.yml/badge.svg)](https://github.com/raphkou/cosmobis/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2611.15471-b31b1b.svg)](https://arxiv.org/abs/2611.15471)

**Pre-release (0.1.0.dev0):** under active validation ahead of a first release; the interface may change.

Angular bispectra and skew spectra of galaxy clustering, weak lensing and intrinsic alignments
(all auto and cross terms), binned and unbinned, and their covariances. Tree level (optionally with the
BiHalofit matter bispectrum), Limber approximation. Theory only.

It computes bispectra, skew spectra, power spectra (through CCL, with linear magnification and photo-z shift and
stretch), data vectors and Gaussian covariances.

- [docs/scope.md](docs/scope.md): what is computed, physical assumptions, what is neglected, tests
- [docs/conventions.md](docs/conventions.md): units, bias and IA conventions, binning, skew spectra, covariances
- [docs/api.md](docs/api.md): API overview and how to extend it
- [examples/](examples/): bispectra and skew spectra of 2 lens + 2 source bins; a Fisher forecast
- [CHANGELOG.md](CHANGELOG.md)

## Installation

Python 3.10 or later.

    pip install "cosmobis @ git+https://github.com/raphkou/cosmobis"

or, from a clone, `pip install .` (`pip install -e .` to develop). The core needs only numpy and scipy;
optional extras:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `ccl` | pyccl, camb | `CCLBackend`, `CAMBBackend` |
| `pt` | pyccl, camb, fast-pt | the above and `cls.predict_ccl` (1-loop power spectra) |
| `fast` | joblib | parallel skew spectrum covariance (`n_jobs`) |
| `test` | pytest | the tests |

e.g. `pip install ".[pt]"`. Without CCL or CAMB, use `TabulatedBackend` with your own P(k), chi(z), H(z) and D(z).

## Example

```python
import numpy as np
import cosmobis as cb

cosmo = cb.Cosmology(Omega_c=0.265, Omega_b=0.049, h=0.674, n_s=0.965, A_s=2.1e-9)
model = cb.Model(cb.CCLBackend(cosmo))           # or cb.CAMBBackend(cosmo), cb.TabulatedBackend(...)

z = np.linspace(1e-3, 3.0, 250)
nz = lambda m, s: np.exp(-0.5 * ((z - m) / s) ** 2)
g0 = cb.NumberCounts(z, nz(0.4, 0.05), cb.bias.Eulerian(b1=1.5, b2=0.1, relations=cb.bias.coevolution),
                     dz=0.01, stretch=1.05, s_mag=0.3, name="g0")
s1 = cb.Shear(z, nz(0.9, 0.2), ia=cb.ia.TATT(A1=0.5, A2=-0.2, Adelta=1.0), m=0.0, name="s1")

l1, l2, l3 = np.array([100, 150]), np.array([120, 150]), np.array([80, 150])
B = cb.bispectrum(model, (g0, s1, s1), l1, l2, l3)

binning = cb.EllBinning.linear(lmin=20, lmax=300, width=40)
Bb = cb.binned_bispectrum(model, (g0, s1, s1), binning)        # Bb.bins, Bb.values, Bb.weight_sum, Bb.n_triplets

f = cb.GaussianFilter.from_fwhm_arcmin(10.0)
S = cb.skew_spectrum(model, (g0, g0, s1), ells=np.arange(20, 300, 20), lmin=20, lmax=300, filters=(f, f, None))

cls = cb.cls.predict_ccl(model.backend, [g0, s1], np.arange(2, 301))   # or cb.Cls(ells, {("g0", "s1"): ...})

survey = cb.Survey(f_sky=0.12, noise={"g0": cb.ShotNoise(0.1), "s1": cb.ShapeNoise(0.27, 2.1)})
dv = cb.DataVector()
dv.add_cls([(g0, g0), (g0, s1), (s1, s1)], cb.EllBinning.linear(20, 300, 20))
dv.add_bispectra([(g0, g0, g0), (g0, s1, s1)], binning)
dv.add_skew_spectra([(g0, g0, s1)], binning, lmin=20, lmax=300, filters=(f, f, None))
values = dv.compute(model, cls)
cov = cb.covariance.covariance(dv, cls, survey)              # Gaussian; blocks of different types uncorrelated
```

## Tests

    pip install -e ".[pt,test]"     # or ".[test]": tests needing CCL/CAMB are skipped
    pytest

The tests need no external code or data: they run on a synthetic cosmology and compare every result with a
direct evaluation of its formula.

## Citation

If you use cosmobis, please cite:

R. Kou and A. Lewis, *From 3x2pt to 4x3pt: calibrating galaxy bias and intrinsic alignments with galaxy
clustering and weak lensing bispectra*, [arXiv:2611.15471](https://arxiv.org/abs/2611.15471) (2026).

```bibtex
@misc{Kou2026,
    author        = {Kou, Rapha{\"e}l and Lewis, Antony},
    title         = {From $3\times2$pt to $4\times3$pt: calibrating galaxy bias and intrinsic alignments with
                     galaxy clustering and weak lensing bispectra},
    year          = {2026},
    eprint        = {2611.15471},
    archivePrefix = {arXiv},
    primaryClass  = {astro-ph.CO},
}
```

With `matter.BiHalofit`, please also cite R. Takahashi et al., *Fitting the nonlinear matter bispectrum by the
Halofit approach*, ApJ 895, 113 (2020), [arXiv:1911.07886](https://arxiv.org/abs/1911.07886).

## Issues and contributions

Bug reports, questions and pull requests are welcome on the GitHub issue tracker.

## Licence

BSD 3-Clause, see [LICENSE](LICENSE).
