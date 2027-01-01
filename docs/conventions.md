# Conventions

## Units

- Distances in Mpc, wavenumbers in 1/Mpc, P(k) in Mpc^3; `Backend.H(z)` is H(z)/c in 1/Mpc.
- `Cosmology(Omega_c, Omega_b, h, n_s, A_s, m_nu, w0, wa, Neff)`; m_nu is the sum of the masses in eV.
- Number densities of `ShotNoise` and `ShapeNoise` in arcmin^-2; sigma_e is the dispersion per component.

## Tracers

- n(z) may have any normalisation; it is normalised on the redshift grid. All tracers of one call share
  the same z grid.
- Photo-z shift and stretch around the mean <z> of the input n(z):
  n(z) -> n(<z> + (z - <z> - dz) / stretch) / stretch, so the mean becomes <z> + dz and the width is
  multiplied by stretch. Multiplicative bias: every shear field is multiplied by (1 + m).
- Magnification (linear): delta_obs = delta_g + (5 s - 2) kappa, with kappa the convergence of sources with
  the (shifted, stretched) n(z) of the galaxy sample and s = dlog10 N(<m) / dm; s = 0.4 gives no
  magnification. The magnification field has the unbiased matter kernels (linear 1, quadratic F2), like shear.
  As for shear, the spin factors of the lensing fields are set to 1 in the bispectra; CCL keeps them in the C_l.
- Galaxy bias (CCL convention): delta_g = b1 delta + b2/2 delta^2 + bs2/2 s^2, with s^2 = s_ij s_ij and
  the Fourier kernel of s^2 equal to mu^2 - 1/3.
- IA (TATT): C1 = -A1 c(z)^eta1 C Omega_m / D(z), C2 = 5 A2 c(z)^eta2 C Omega_m / D(z)^2,
  C1delta = Adelta C1, c(z) = (1 + z) / (1 + z_piv), C = 0.0134.

## Bispectra

- `bispectrum` returns the reduced angular bispectrum b(l1, l2, l3) (no Gaunt factor): the full bispectrum
  is G(l1, l2, l3) b, with the Gaunt weight w = G^2 = (l1 l2 l3; 0 0 0)^2 (2l1+1)(2l2+1)(2l3+1) / (4 pi).
- The order of the tracers is the order of the legs: (A, B, C) at (l1, l2, l3).
- Bins of `EllBinning` are half-open [e_i, e_(i+1)); `EllBinning.linear(lmin, lmax, width)` includes lmax.
- A binned bispectrum is the mode-weighted mean B_b = sum_(l in b) w b / W_b, W_b = sum w, over the
  triplets of the bin that satisfy the triangle and parity conditions. `BinnedBispectrum` also gives W_b and
  the number of triplets. With `remove_duplicates`, bin triples that are equal under a permutation of
  identical tracers are kept once.

## Limber projection of the bispectrum

What `limber.py` computes. A tracer is a sum of fields (`tracers.base.Field`). A field has a radial window W(z), an
amplitude A (e.g. 1 + m), a linear kernel L(z) and a quadratic kernel Q, itself a sum of angular terms T (F2,
delta2, s2, tatt_t; see `kernels.Leg`) times factors that depend only on z:

    Q(l1, l2, l3; z) = sum_T T(l1, l2, l3) Q_T(z).

For one field per tracer (fields 1, 2, 3 on the legs l1, l2, l3), the tree-level bispectrum in the Limber
approximation is

    B(l1, l2, l3) = A_1 A_2 A_3 sum_z w(z) W_1(z) W_2(z) W_3(z)
                    sum_c 2 Q_c(l1, l2, l3; z) L_a(z) L_b(z) P(k_a, z) P(k_b, z),

where c = 1, 2, 3 is the leg that carries the quadratic kernel, a and b are the two other (linear) legs,
k = (l + 1/2) / chi(z), and w(z) = dz H(z)^2 / chi(z)^4 is the Limber z-weight (trapezoidal dz) of `Model.limber`.
The bispectrum of the tracers is the sum of this over all triplets of fields.

Fast path. Since the angular term T depends only on the multipoles and its factor Q_T only on z, each pair
(quadratic leg c, angular term T) contributes to B

    2 T(l1, l2, l3) G(l_a, l_b),    with    G(l_a, l_b) = sum_z weight(z) P(k_a, z) P(k_b, z),

    weight(z) = sum over field triplets of A_1 A_2 A_3 w W_1 W_2 W_3 L_a L_b Q_T           (z_weights_per_term).

G is a (lmax + 1, lmax + 1) matrix, computed once for all multipoles as the matrix product P diag(weight) P^T
(`separable_terms`). B on any triplet is then a lookup in G times the angular term (`evaluate`).

Beyond tree level. A matter model with `separable = False` (e.g. `matter.BiHalofit`) adds
L_1 L_2 L_3 (B_model - B_tree) for matter, i.e. sum_z weight_c(z) (B_model - B_tree)(k_1, k_2, k_3; z) with
weight_c = w prod over the legs of (sum over the fields of the leg of A W L) (`correction_z_weight`). It is summed
triplet by triplet (`generic`, `correction_bispectrum`); binned bispectra and skew spectra compute it once per
sorted triplet l1 <= l2 <= l3, since it is symmetric in the three multipoles.

Redshift nodes of the correction. The correction varies slowly with z compared with the grid of the tracers, so
with `z_nodes` (`BiHalofit(z_nodes=100)`, the default) each bispectrum computes it on about z_nodes redshifts,
uniform in log(chi + 300 Mpc) over the range that holds all but 1e-8 of the summed |weight_c| on each side. It is a
cubic spline f = I f_nodes in between, so sum_z weight_c f = (I^T weight_c) . f_nodes: the spline is folded into
the weights once (`limber.correction_z_weights`), and the correction of several bispectra is evaluated on the union
of their nodes. The error on B is at most 2e-5 for galaxy and shear bins (median 3e-8);
`z_nodes=None` computes it at every redshift. BiHalofit also computes the shape of the triangle (r1, r2, F2) once
per triplet, the coefficients that depend only on z once per redshift, and the powers q^x as exp(x log q).

## Skew spectra

- S_AB,C(l) = sum_(l1, l2) (2l1+1)(2l2+1)/(4 pi) (l1 l2 l; 0 0 0)^2 W_A(l1) W_B(l2) W_C(l) b(l1, l2, l),
  lmin <= l1, l2 <= lmax: the cross power spectrum of the product of the filtered maps A and B with the
  filtered map C.
- `GaussianFilter(theta)`: W(l) = exp(-l(l+1) theta^2 / 2) (theta in radians); `None` means no filter.
- A binned skew spectrum is the uniform mean over the multipoles of the bin, S_b = sum_(l in b) S_l / n_b.

## Covariances

- Power spectra: (2l+1)-weighted bin means, Cov = sum_l (2l+1) [C^AC C^BD + C^AD C^BC] / (f_sky N_b N_b').
- Bispectra: Gaussian covariance of the mode-weighted bin means, all Wick contractions that map each bin
  onto an equal bin, divided by f_sky W_p W_q. Bins of different binnings (e.g. per-tracer scale cuts) are
  correlated through the multipoles they share.
- Skew spectra: Gaussian covariance of the bin means S_b, all six Wick contractions.
- C_l used in covariances are signal + noise; noise is added to the auto spectrum of each tracer only.
- `covariance(dv, cls, survey)` is block diagonal between C_l, bispectra and skew spectra.
