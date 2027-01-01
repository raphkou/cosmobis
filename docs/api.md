# API overview

```
Cosmology            parameters (frozen dataclass, .replace)
  CCLBackend         P(k), chi, H, growth from CCL (CAMB transfer)      [extra: ccl]
                     extra_camb_params={"HMCode_logT_AGN": 7.7} etc.
  CAMBBackend        same, directly from CAMB                           [extra: ccl]
  TabulatedBackend   same, from user tables
Model(backend, matter=TreeLevel())
  matter.TreeLevel(pk="linear")                   tree-level matter bispectrum (default)
  matter.BiHalofit(z_nodes=100)                    BiHalofit fitting formula (Takahashi et al. 2020); needs
                                                   backend.n_s (TabulatedBackend(..., n_s=...)); z_nodes: redshifts
                                                   of the correction per bispectrum (None: all)

bias.Eulerian(b1, b2, bs2, b3nl, bk2, relations)   bias.coevolution
ia.TATT(A1, A2, Adelta, eta1, eta2, z_piv)
NumberCounts(z, nz, bias, dz, stretch, s_mag, name)
Shear(z, nz, ia, m, dz, stretch, name)

bispectrum(model, tracers, l1, l2, l3)             reduced bispectrum, unbinned
EllBinning.linear / .log / (edges)
binned_bispectrum(model, tracers, binning)         -> BinnedBispectrum
binned_bispectra(model, triples, binning, kernels=None)   several triples
BispectrumKernels(binning, names) / .for_tracers(model, triples, binning)
                                                   w x angular kernels summed over the bins: depend only on
                                                   the binning; build once, pass as kernels= for every cosmology
GaussianFilter, FunctionFilter
skew_spectrum(model, tracers, ells, lmin, lmax, filters)
binned_skew_spectrum(model, tracers, binning, lmin, lmax, filters)
binned_skew_spectra(model, [(tracers, filters)], binning, lmin, lmax, kernels=None)   many spectra
SkewKernels(binning, lmin, lmax, names, filters_ab, filters_c) / .for_items(model, items, binning, lmin, lmax)
                                                   same idea for the skew spectra

Cls(ells, {(a, b): C_l})                           user power spectra
cls.predict_ccl(backend, tracers, ells)            power spectra from CCL (1-loop EPT), CCLBackend only [extra: pt]

Survey(f_sky, noise={name: ShotNoise | ShapeNoise})
DataVector().add_cls / .add_bispectra / .add_skew_spectra, .compute(model, cls), .labels()
                                                   compute() builds the kernels once (dv.kernels) and reuses them
covariance.covariance(dv, cls, survey)             Gaussian, block diagonal by statistic
covariance.gaussian_2pt / gaussian_3pt / gaussian_skew(..., n_jobs=None)   skew: processes via joblib
wigner.w3j_000, wigner.gaunt_weight                computed on the fly
```

## Extending

- Matter bispectrum: subclass `matter.MatterBispectrum`. A model that is a sum of products of P(k) and
  kernels keeps `separable = True` and reuses the fast path; any other model sets `separable = False` and
  implements `correction(L1, L2, L3, chi, pk1, pk2, pk3, z, backend)` = B_model - B_tree at k_i = L_i / chi
  (L_i = l_i + 1/2; pk_i: the P(k) of the tree-level terms), evaluated triplet by triplet in unbinned and binned
  bispectra and skew spectra (`matter.BiHalofit` is an example). Its attribute `z_nodes` (None: every redshift)
  sets the redshifts where the correction is computed, interpolated in between (see conventions.md).
- Bias: subclass `bias.BiasModel` (`linear(z)`, `quadratic(z)` as a list of (kernel name, coefficient)).
  Relations between parameters are plain functions in a dict.
- IA: subclass `ia.IAModel` (`kernels(z, backend)`).
- Power spectra: anything that builds a `Cls` (e.g. another Boltzmann or 3x2pt code).
- Covariance: subclass `covariance.CovarianceTerm` and pass it in `terms=`; non-Gaussian terms and the
  2pt x 3pt cross covariance go there.
