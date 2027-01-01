"""Gaussian covariance of binned bispectra (full sky scaled by f_sky)."""
from collections import defaultdict
from itertools import permutations

import numpy as np

from ..wigner import gaunt_weight


def gaussian_3pt(entries, cls, survey):
    """Gaussian covariance of the mode-weighted bin means B_p = sum_l w(l) B(l) / W_p of binned_bispectra:

        Cov[B_p, B_q] = sum_perm sum_l w(l) prod_j C^{u_j v_perm(j)}(l_j) / (f_sky W_p W_q)

    u and v are the tracers of the legs of p and q, C the signal plus noise spectra and W_p = sum_l w(l) over the
    triplets of p. The sum over l runs over the triplets of p whose legs, reordered by perm, are a triplet of q.
    Entries may come from different binnings: bins that share multipoles are correlated through them.

    Parameters
    ----------
    entries : list of (tuple of 3 str, tuple of 3 int, EllBinning)
        Tracer names and bin indices of each binned bispectrum value, in data-vector order.
    cls : Cls
        Signal power spectra, covering all the bins.
    survey : Survey
        Sky fraction and noise.

    Returns
    -------
    array, shape (len(entries), len(entries))
        Covariance of the binned bispectrum values.
    """
    shapes, legs = _group_by_shape(entries)
    shape_list = list(shapes)
    weight_sums = [_weight_sum(shape) for shape in shape_list]

    cov = np.zeros((len(entries), len(entries)))
    for perm in permutations(range(3)):
        for p, q, ells in _overlaps(shape_list, perm):
            w = gaunt_weight(*np.meshgrid(*ells, indexing="ij"))
            if not w.any():                                     # no triplet passes the triangle and parity rules
                continue
            rows, cols = shapes[shape_list[p]], shapes[shape_list[q]]

            # C^{xy}(l_j) for every pair of tracers met in the two shapes, on the shared multipoles of each leg
            tracers = sorted({name for i in rows + cols for name in legs[i]})
            index = {name: k for k, name in enumerate(tracers)}
            cl_mats = [np.array([[survey.total(cls, x, y, l) for y in tracers] for x in tracers]) for l in ells]
            tracers_p = np.array([[index[name] for name in legs[i]] for i in rows])
            tracers_q = np.array([[index[name] for name in legs[i]] for i in cols])

            block = _block(w, cl_mats, tracers_p, tracers_q, perm)
            block /= survey.f_sky * weight_sums[p] * weight_sums[q]
            cov[np.ix_(rows, cols)] += block
            if p != q:                                          # _overlaps skips q < p: it is this block transposed
                cov[np.ix_(cols, rows)] += block.T
    return 0.5 * (cov + cov.T)                                  # already symmetric up to rounding


def _ranges(binning, bins):
    """Multipole range [lo, hi) of each leg.

    Parameters
    ----------
    binning : EllBinning
        Multipole bins.
    bins : tuple of 3 int
        Bin indices of the three legs.

    Returns
    -------
    tuple of 3 (int, int)
        [lo, hi) of each leg.
    """
    return tuple((int(binning.edges[b]), int(binning.edges[b + 1])) for b in bins)


def _group_by_shape(entries):
    """Group the entries by shape, the sorted multipole ranges of their legs. Entries of one shape share their sums
    over multipoles, whatever their tracers and from whichever binning they come.

    Parameters
    ----------
    entries : list of (tuple of 3 str, tuple of 3 int, EllBinning)
        As in gaussian_3pt.

    Returns
    -------
    shapes : dict
        Shape (tuple of 3 (lo, hi), sorted) -> indices of its entries.
    legs : list of list of 3 str
        Tracer names of each entry, with its legs reordered like the ranges of its shape.
    """
    shapes = defaultdict(list)
    legs = []
    for i, (names, bins, binning) in enumerate(entries):
        ranges = _ranges(binning, bins)
        order = sorted(range(3), key=lambda j: ranges[j])
        shapes[tuple(ranges[j] for j in order)].append(i)
        legs.append([names[j] for j in order])
    return dict(shapes), legs


def _weight_sum(shape):
    """W = sum of the mode weights w(l) over the triplets of a shape.

    Parameters
    ----------
    shape : tuple of 3 (int, int)
        Multipole range [lo, hi) of each leg.

    Returns
    -------
    float
        W.
    """
    return gaunt_weight(*np.meshgrid(*[np.arange(*r) for r in shape], indexing="ij")).sum()


def _overlaps(shapes, perm):
    """Pairs of shapes p <= q whose legs overlap once those of q are reordered by perm.

    Parameters
    ----------
    shapes : list of tuple of 3 (int, int)
        Multipole range [lo, hi) of each leg of each shape.
    perm : tuple of 3 int
        Leg j of p is paired with leg perm[j] of q.

    Yields
    ------
    p, q : int
        Indices of the two shapes.
    ells : list of 3 int array
        Multipoles shared by leg j of p and leg perm[j] of q.
    """
    ranges = np.array(shapes)                                   # (n_shapes, 3 legs, lo / hi)
    q_ranges = ranges[:, list(perm)]
    lo = np.maximum(ranges[:, None, :, 0], q_ranges[None, :, :, 0])
    hi = np.minimum(ranges[:, None, :, 1], q_ranges[None, :, :, 1])
    for p, q in zip(*np.nonzero(np.all(lo < hi, axis=2))):
        if p <= q:
            yield p, q, [np.arange(lo[p, q, j], hi[p, q, j]) for j in range(3)]


def _block(w, cl_mats, tracers_p, tracers_q, perm):
    """sum_l w(l) prod_j C^{u_j v_perm(j)}(l_j) for every entry u of shape p (rows) and v of shape q (columns).

    Parameters
    ----------
    w : array (n_0, n_1, n_2)
        Mode weights of the shared triplets.
    cl_mats : list of 3 array (n_tracers, n_tracers, n_j)
        C^{xy} on the shared multipoles of each leg.
    tracers_p, tracers_q : int array (n_entries, 3)
        Tracer index of each leg of each entry of p and q.
    perm : tuple of 3 int
        Leg j of p is paired with leg perm[j] of q.

    Returns
    -------
    array, shape (n_entries_p, n_entries_q)
        Block of the covariance before the 1 / (f_sky W_p W_q) normalisation.
    """
    def legs_of(u):
        """C^{u_j x}(l_j) of the three legs of an entry.

        Parameters
        ----------
        u : array of int, shape (3,)
            Tracer index of each leg.

        Returns
        -------
        list of 3 array, shape (n_tracers, n_j)
            C^{u_j x} on the multipoles of leg j, for all tracers x.
        """
        return [cl_mats[j][u[j]] for j in range(3)]

    # T[x, y, z] = sum_l w(l) C^{u_0 x}(l_0) C^{u_1 y}(l_1) C^{u_2 z}(l_2), for all tracers x, y, z on the side of q.
    # Every row contracts arrays of the same shapes, so the einsum order is found once.
    path = np.einsum_path("abc,xa,yb,zc->xyz", w, *legs_of(tracers_p[0]), optimize="greedy")[0]
    block = np.empty((len(tracers_p), len(tracers_q)))
    for r, u in enumerate(tracers_p):
        T = np.einsum("abc,xa,yb,zc->xyz", w, *legs_of(u), optimize=path)
        # leg j of p meets leg perm[j] of q: read T at the tracers of q's legs in that order
        block[r] = T[tracers_q[:, perm[0]], tracers_q[:, perm[1]], tracers_q[:, perm[2]]]
    return block
