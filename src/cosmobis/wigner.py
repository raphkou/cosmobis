"""Wigner 3j symbols (l1 l2 l3; 0 0 0), computed on the fly from their closed form."""
import numpy as np
from scipy.special import gammaln


def nonzero(l1, l2, l3):
    """True where (l1 l2 l3; 0 0 0) can be non-zero: l1 + l2 + l3 even and the triangle condition.

    Parameters
    ----------
    l1, l2, l3 : array of int
        Multipoles, broadcast together.

    Returns
    -------
    array of bool
        Mask.
    """
    return ((l1 + l2 + l3) % 2 == 0) & (l3 >= np.abs(l1 - l2)) & (l3 <= l1 + l2)


def w3j_000(l1, l2, l3):
    """Wigner 3j symbol (l1 l2 l3; 0 0 0); zero when l1 + l2 + l3 is odd or the triangle condition fails.

    Parameters
    ----------
    l1, l2, l3 : array of int
        Multipoles, broadcast together.

    Returns
    -------
    array
        3j symbols.
    """
    l1, l2, l3 = np.broadcast_arrays(*(np.asarray(x, dtype=np.int64) for x in (l1, l2, l3)))
    J = l1 + l2 + l3
    ok = nonzero(l1, l2, l3)
    out = np.zeros(l1.shape)
    a, b, c, J = l1[ok], l2[ok], l3[ok], J[ok]
    g = J // 2
    log = (0.5 * (gammaln(J - 2 * a + 1) + gammaln(J - 2 * b + 1) + gammaln(J - 2 * c + 1) - gammaln(J + 2))
           + gammaln(g + 1) - gammaln(g - a + 1) - gammaln(g - b + 1) - gammaln(g - c + 1))
    out[ok] = np.where(g % 2 == 0, 1.0, -1.0) * np.exp(log)
    return out


def gaunt_weight(l1, l2, l3):
    """Mode weight (l1 l2 l3; 0 0 0)^2 (2 l1 + 1)(2 l2 + 1)(2 l3 + 1) / (4 pi).

    Parameters
    ----------
    l1, l2, l3 : array of int
        Multipoles, broadcast together.

    Returns
    -------
    array
        Weights.
    """
    l1, l2, l3 = (np.asarray(x) for x in (l1, l2, l3))
    return w3j_000(l1, l2, l3)**2 * (2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4.0 * np.pi)


def triplets(lmin, lmax, l1_values=None):
    """Non-zero triplets with lmin <= l1, l2, l3 <= lmax, yielded in chunks of fixed l1.

    Parameters
    ----------
    lmin, lmax : int
        Multipole range of the three legs.
    l1_values : iterable of int, optional
        Values of l1 to loop over; default all of [lmin, lmax].

    Yields
    ------
    l1, l2, l3 : array of int
        Triplets of one value of l1.
    """
    ls = np.arange(lmin, lmax + 1)
    for l1 in (ls if l1_values is None else l1_values):
        l2, l3 = np.meshgrid(ls, ls, indexing="ij")
        keep = nonzero(l1, l2, l3)
        yield np.full(keep.sum(), l1), l2[keep], l3[keep]


def sorted_triplets(lmin, lmax, chunk_size=20000):
    """Non-zero triplets with lmin <= l1 <= l2 <= l3 <= lmax, yielded in chunks of at most chunk_size triplets.

    Parameters
    ----------
    lmin, lmax : int
        Multipole range of the three legs.
    chunk_size : int
        Largest number of triplets in a chunk.

    Yields
    ------
    l1, l2, l3 : array of int
        Triplets, l1 fixed within a chunk.
    """
    for l1 in range(lmin, lmax + 1):
        l2, l3 = np.meshgrid(np.arange(l1, lmax + 1), np.arange(l1, lmax + 1), indexing="ij")
        keep = (l3 >= l2) & nonzero(l1, l2, l3)
        l2, l3 = l2[keep], l3[keep]
        for start in range(0, len(l2), chunk_size):
            part = slice(start, start + chunk_size)
            yield np.full(len(l2[part]), l1), l2[part], l3[part]
