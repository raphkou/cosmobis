"""Binned bispectra by a direct sum over the triplets (the algorithm before BispectrumKernels), for the tests."""
import numpy as np

from cosmobis import limber
from cosmobis.bispectrum import _common_z
from cosmobis.wigner import gaunt_weight, triplets


def binned_bispectrum_direct(model, tracers, binning):
    """sum(w B) / sum(w) over the triplets of each bin triple, as an (n_bins,) * 3 array (nan for empty bins).

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum (tree level).
    tracers : tuple of 3 Tracer
        Tracers of the legs l1, l2, l3.
    binning : EllBinning
        Multipole bins, shared by the three legs.
    """
    nb, lmax = binning.n_bins, binning.lmax
    terms = limber.separable_terms(tuple(t.fields(model) for t in tracers), model.limber(_common_z(tracers), lmax),
                                   lmax)
    wB, w_sum = np.zeros(nb**3), np.zeros(nb**3)
    for l1, l2, l3 in triplets(binning.lmin, lmax):
        flat = (binning.index(l1) * nb + binning.index(l2)) * nb + binning.index(l3)
        w = gaunt_weight(l1, l2, l3)
        w_sum += np.bincount(flat, weights=w, minlength=nb**3)
        wB += np.bincount(flat, weights=w * limber.evaluate(terms, l1, l2, l3), minlength=nb**3)
    with np.errstate(invalid="ignore"):
        return (wB / w_sum).reshape((nb,) * 3)
