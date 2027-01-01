"""Gaussian covariance of skew spectra (full sky scaled by f_sky)."""
from itertools import permutations

import numpy as np

from cosmobis.skew import _apply
from cosmobis.wigner import w3j_000


def gaussian_skew_direct(entries, cls, survey):
    """Gaussian covariance of skew spectra averaged over the multipoles of each bin, S_b = sum_(l in b) S_l / n_b.

    For one Wick contraction sigma (leg k of p paired with leg sigma(k) of q), the triplet (l1, l2, l) of p adds
    (l1 l2 l; 0 0 0)^2 / (4 pi f_sky) prod_(k: sigma(k) != 2) (2 l_k + 1) / (2 l + 1) x filters x prod_k C^{p_k q_sigma(k)}(l_k)
    to Cov[S^p_l, S^q_m], with m the multipole of p that sits in the C slot of q.

    Parameters
    ----------
    entries : list of (tuple of 3 str, tuple of 3 Filter or None, EllBinning, int, int)
        Tracer names, filters, binning of l, and lmin, lmax of l1 and l2, of each skew spectrum.
    cls : Cls
        Signal power spectra, covering all the multipoles.
    survey : Survey
        Sky fraction and noise.
    """
    sizes = [e[2].n_bins for e in entries]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    cov = np.zeros((offsets[-1], offsets[-1]))
    for p, (names_p, filters_p, bins_p, lmin_p, lmax_p) in enumerate(entries):
        side = np.arange(lmin_p, lmax_p + 1)
        a1, a2 = (x.ravel() for x in np.meshgrid(side, side, indexing="ij"))
        width_p = np.diff(bins_p.edges)
        for ell in range(bins_p.lmin, bins_p.lmax + 1):
            keep = ((a1 + a2 + ell) % 2 == 0) & (ell >= np.abs(a1 - a2)) & (ell <= a1 + a2)
            l = (a1[keep], a2[keep], np.full(keep.sum(), ell))
            base = w3j_000(*l)**2 / (4.0 * np.pi * survey.f_sky) / (2 * ell + 1)
            base = base * _apply(filters_p[0], l[0]) * _apply(filters_p[1], l[1]) * _apply(filters_p[2], l[2])
            base = base / width_p[bins_p.index(ell)]
            for q, (names_q, filters_q, bins_q, lmin_q, lmax_q) in enumerate(entries):
                block = np.zeros(bins_q.n_bins)
                for sigma in permutations(range(3)):
                    m = [None] * 3                       # multipoles in q's legs
                    for k in range(3):
                        m[sigma[k]] = l[k]
                    bq = bins_q.index(m[2])
                    ok = (bq >= 0) & (m[0] >= lmin_q) & (m[0] <= lmax_q) & (m[1] >= lmin_q) & (m[1] <= lmax_q)
                    if not ok.any():
                        continue
                    term = base[ok]
                    for k in range(3):
                        lk = l[k][ok]
                        term = term * survey.total(cls, names_p[k], names_q[sigma[k]], lk)
                        if sigma[k] != 2:
                            term = term * (2 * lk + 1)
                    term = term * _apply(filters_q[0], m[0][ok]) * _apply(filters_q[1], m[1][ok]) \
                        * _apply(filters_q[2], m[2][ok]) / np.diff(bins_q.edges)[bq[ok]]
                    block += np.bincount(bq[ok], weights=term, minlength=bins_q.n_bins)
                cov[offsets[p] + bins_p.index(ell), offsets[q]:offsets[q + 1]] += block
    return 0.5 * (cov + cov.T)
