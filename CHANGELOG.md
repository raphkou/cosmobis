# Changelog

## 0.1.0.dev0 (unreleased)

Pre-release, under validation ahead of the first release (0.1.0); the interface may change.

- Unbinned and binned angular bispectra of number counts and shear (with TATT intrinsic alignments), all auto and
  cross combinations; tree-level matter bispectrum, Limber approximation.
- BiHalofit matter bispectrum (`matter.BiHalofit`, Takahashi et al. 2020) in unbinned and binned bispectra and skew
  spectra, computed on about 100 redshift nodes per bispectrum and interpolated by a cubic spline
  (`BiHalofit(z_nodes=100)`; `None` for every redshift; error on B at most 2e-5). Custom matter models implement
  `MatterBispectrum.correction(L1, L2, L3, chi, pk1, pk2, pk3, z, backend)`.
- Skew spectra, unbinned and binned, with any harmonic filters.
- Second-order Eulerian galaxy bias with relations (co-evolution), linear magnification, photo-z shift and stretch,
  multiplicative shear bias.
- Cosmology backends: CCL (CAMB transfer), CAMB, tabulated; power spectra from CCL (1-loop EPT) or given by the user.
- Data vectors and Gaussian covariances of power spectra, binned bispectra and skew spectra.
