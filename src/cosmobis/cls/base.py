"""Cls: container of angular power spectra, whatever produced them."""
import numpy as np


class Cls:
    """Unbinned angular power spectra of pairs of tracers, on one grid of integer multipoles.

    Parameters
    ----------
    ells : array of int
        Consecutive multipoles.
    spectra : dict
        {(name_a, name_b): C_l on ells}; one order of each pair is enough.
    """

    def __init__(self, ells, spectra):
        self.ells = np.asarray(ells, dtype=np.int64)
        if np.any(np.diff(self.ells) != 1):
            raise ValueError("ells must be consecutive integers")
        self.spectra = {key: np.asarray(cl, dtype=float) for key, cl in spectra.items()}

    def __call__(self, a, b, ells=None):
        """C_l of the pair (a, b).

        Parameters
        ----------
        a, b : str
            Names of the tracers.
        ells : array of int, optional
            Multipoles; default all of self.ells.

        Returns
        -------
        array
            C_l at ells (or at all self.ells).
        """
        cl = self.spectra[(a, b)] if (a, b) in self.spectra else self.spectra[(b, a)]
        return cl if ells is None else cl[np.asarray(ells) - self.ells[0]]

    def binned(self, a, b, binning):
        """(2l + 1)-weighted mean of C_l in each bin.

        Parameters
        ----------
        a, b : str
            Names of the tracers.
        binning : EllBinning
            Multipole bins.

        Returns
        -------
        array, shape (n_bins,)
            Binned C_l.
        """
        out = np.empty(binning.n_bins)
        for k in range(binning.n_bins):
            ell = binning.ells(k)
            out[k] = np.sum((2 * ell + 1) * self(a, b, ell)) / np.sum(2 * ell + 1)
        return out
