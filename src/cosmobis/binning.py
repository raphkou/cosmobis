"""Multipole bins."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_array


def sum_by_bin(bins, values, n_bins):
    """Sum of the rows of values that fall in each bin: array (n_bins, ...).

    Parameters
    ----------
    bins : array of int, shape (N,)
        Bin of each row, in [0, n_bins).
    values : array, shape (N,) or (N, M)
        Values to sum.
    n_bins : int
        Number of bins.

    Returns
    -------
    array, shape (n_bins,) or (n_bins, M)
        Sums.
    """
    to_bins = coo_array((np.ones(len(bins)), (bins, np.arange(len(bins)))), shape=(n_bins, len(bins)))
    return to_bins @ values


@dataclass(frozen=True, eq=False)
class EllBinning:
    """Bins [edges[k], edges[k + 1]) of integer multipoles.

    Parameters
    ----------
    edges : array of int
        Increasing bin edges; the last one is excluded.
    """
    edges: np.ndarray

    @classmethod
    def linear(cls, lmin, lmax, width):
        """Bins of equal width from lmin to lmax included; the last one may be narrower.

        Parameters
        ----------
        cls : type
            EllBinning or a subclass (implicit for a classmethod).
        lmin, lmax : int
            First and last multipole.
        width : int
            Bin width.

        Returns
        -------
        EllBinning
            The bins.
        """
        edges = np.arange(lmin, lmax + 1, width)
        return cls(np.append(edges, lmax + 1) if edges[-1] < lmax + 1 else edges)

    @classmethod
    def log(cls, lmin, lmax, n_bins):
        """Logarithmic bins from lmin to lmax included; edges are rounded and duplicates removed.

        Parameters
        ----------
        cls : type
            EllBinning or a subclass (implicit for a classmethod).
        lmin, lmax : int
            First and last multipole.
        n_bins : int
            Number of bins before duplicates are removed.

        Returns
        -------
        EllBinning
            The bins.
        """
        return cls(np.unique(np.rint(np.geomspace(lmin, lmax + 1, n_bins + 1)).astype(int)))

    @property
    def lmin(self):
        """First multipole of the first bin."""
        return int(self.edges[0])

    @property
    def lmax(self):
        """Last multipole of the last bin (included)."""
        return int(self.edges[-1]) - 1

    @property
    def n_bins(self):
        """Number of bins."""
        return len(self.edges) - 1

    def index(self, ell):
        """Bin of each multipole, -1 outside [lmin, lmax].

        Parameters
        ----------
        ell : array of int
            Multipoles.

        Returns
        -------
        array of int
            Bin index of each multipole, -1 outside.
        """
        b = np.searchsorted(self.edges, ell, side="right") - 1
        return np.where((b >= 0) & (b < self.n_bins), b, -1)

    def ells(self, k):
        """Multipoles of bin k.

        Parameters
        ----------
        k : int
            Bin index.

        Returns
        -------
        array of int
            Multipoles of the bin.
        """
        return np.arange(self.edges[k], self.edges[k + 1])
