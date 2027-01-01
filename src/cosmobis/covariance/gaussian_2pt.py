"""Gaussian covariance of binned angular power spectra."""
import numpy as np


def _bin_matrix(binning, ells):
    """M[b, l] = (2l + 1) / N_b for l in bin b, the binning of C_l.

    Parameters
    ----------
    binning : EllBinning
        Multipole bins.
    ells : array of int
        Consecutive multipoles covering the bins.

    Returns
    -------
    array, shape (n_bins, len(ells))
        Binning matrix M.
    """
    M = np.zeros((binning.n_bins, len(ells)))
    for k in range(binning.n_bins):
        ell = binning.ells(k)
        M[k, ell - ells[0]] = (2 * ell + 1) / np.sum(2 * ell + 1)
    return M


def gaussian_2pt(spectra, cls, survey):
    """Cov[C^AB_b, C^CD_b'] = sum_l (2l+1) [C^AC C^BD + C^AD C^BC](l) / (f_sky N_b N_b'), l in both bins,
    N_b = sum_(l in b) (2l + 1); exact for the (2l + 1)-weighted bin means.

    Parameters
    ----------
    spectra : list of (str, str, EllBinning)
        Tracer names and binning of each power spectrum, in data-vector order.
    cls : Cls
        Signal power spectra, covering all the bins.
    survey : Survey
        Sky fraction and noise.

    Returns
    -------
    array
        Covariance of the binned C_l, in the order of spectra and of their bins.
    """
    lo = min(b.lmin for _, _, b in spectra)
    hi = max(b.lmax for _, _, b in spectra)
    ells = np.arange(lo, hi + 1)
    M = [_bin_matrix(b, ells) for _, _, b in spectra]
    sizes = [m.shape[0] for m in M]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    cov = np.zeros((offsets[-1], offsets[-1]))
    C = lambda x, y: survey.total(cls, x, y, ells)
    for p, (a, b, _) in enumerate(spectra):
        for q, (c, d, _) in enumerate(spectra[p:], p):
            S = (C(a, c) * C(b, d) + C(a, d) * C(b, c)) / ((2 * ells + 1) * survey.f_sky)
            block = (M[p] * S) @ M[q].T
            cov[offsets[p]:offsets[p + 1], offsets[q]:offsets[q + 1]] = block
            cov[offsets[q]:offsets[q + 1], offsets[p]:offsets[p + 1]] = block.T
    return cov
