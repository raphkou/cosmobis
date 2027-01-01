# Scope and assumptions

cosmobis computes theory predictions for the angular three-point statistics of galaxy clustering,
cosmic shear and intrinsic alignments, for every auto and cross combination of tracers:

- unbinned bispectra B(l1, l2, l3);
- binned bispectra (mode-weighted bin means);
- skew spectra (unbinned and binned) with any harmonic filters;
- Gaussian covariances of power spectra, binned bispectra and skew spectra;
- optionally, the power spectra C_l themselves (through CCL), so that one call gives a 2pt + 3pt data vector.

It is a theory code: it does not measure anything from maps or catalogues, and it does not sample
posteriors.

## Physics

| Ingredient | Version 1 |
| --- | --- |
| Matter bispectrum | Tree level (standard perturbation theory, F2 kernel), or the BiHalofit fitting formula (`matter.BiHalofit`, Takahashi et al. 2020, dark matter only) for the matter part, the bias and IA quadratic terms staying at tree level. Interface open to other models (`cosmobis.matter.MatterBispectrum`). |
| P(k) in the bispectrum | Linear by default; `TreeLevel(pk="nonlinear")` uses the non-linear spectrum of the backend. |
| Galaxy bias | Second-order Eulerian bias b1, b2, bs2 (constant per tracer), relations such as co-evolution `bs2 = -4/7 (b1 - 1)`. Bias is with respect to the total matter field. |
| Intrinsic alignments | TATT (A1, A2, Adelta, redshift slopes); NLA is A2 = Adelta = 0. |
| Magnification | Linear magnification bias of galaxy clustering, delta_obs = delta_g + (5 s - 2) kappa, s constant or a function of z. |
| Systematics | Photo-z shift dz and stretch of each n(z); multiplicative shear bias m. |
| Projection | Limber approximation, flat-sky Limber k = (l + 1/2) / chi. |
| Covariance | Gaussian, full sky scaled by 1/f_sky; blocks of different statistics (C_l, bispectra, skew spectra) are uncorrelated. |

## Neglected in version 1

- beyond-Limber projection;
- reduced shear, source clustering and source-lens coupling, post-Born corrections;
- second-order magnification terms (delta_g kappa, kappa^2, lensing deflection of the galaxy field);
- separate bias with respect to cold dark matter + baryons in massive neutrino cosmologies;
- loop corrections of the matter bispectrum, and baryonic effects on it;
- non-Gaussian covariance terms, super-sample covariance, and the C_l x bispectrum cross covariance;
- the effect of masks beyond the 1/f_sky scaling.

These are the places where the interfaces are meant to grow (see [api.md](api.md)).

## Tests

`tests/` runs on a synthetic tabulated cosmology (no external code or data): bispectra are compared with the
tree-level formula written out directly (and the BiHalofit correction with a direct z-sum), binned values and skew
spectra with direct sums over multipoles, and the Gaussian covariances with element-by-element sums; the fast
algorithms are checked against the direct ones.
