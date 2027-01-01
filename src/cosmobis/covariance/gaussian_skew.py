"""Gaussian covariance of skew spectra (full sky scaled by f_sky)."""
import os
from itertools import permutations

import numpy as np

try:
    from joblib import Parallel, delayed
except ImportError:                 # optional (extra "fast"): one process
    Parallel = delayed = None

from ..skew import _apply
from ..wigner import w3j_000


def gaussian_skew(entries, cls, survey, n_jobs=None):
    """Gaussian covariance of skew spectra averaged over the multipoles of each bin, S_b = sum_(l in b) S_l / n_b.

    For one Wick contraction sigma (leg k of p paired with leg sigma(k) of q), the triplet (l1, l2, l) of p adds
    (l1 l2 l; 0 0 0)^2 / (4 pi f_sky) prod_(k: sigma(k) != 2) (2 l_k + 1) / (2 l + 1) x filters x prod_k C^{p_k q_sigma(k)}(l_k)
    to Cov[S^p_l, S^q_m], with m the multipole of p that sits in the C slot of q. Every factor but the Wigner symbol
    depends on one multipole, so for each l the sum over the other legs is one matrix product with the slab
    (l1 l2 l; 0 0 0)^2, shared by all pairs of spectra; the rest is vectorised over q. Cost ~ n^2 L^2 for n spectra
    and L multipoles. Only the blocks q >= p are computed, the others by symmetry.

    Parameters
    ----------
    entries : list of (tuple of 3 str, tuple of 3 Filter or None, EllBinning, int, int)
        Tracer names, filters, binning of l, and lmin, lmax of l1 and l2, of each skew spectrum.
    cls : Cls
        Signal power spectra, covering all the multipoles.
    survey : Survey
        Sky fraction and noise.
    n_jobs : int, optional
        Number of processes (needs joblib); default all the cores.

    Returns
    -------
    array
        Covariance of the binned skew spectra, in the order of entries and of their bins.
    """
    lo = min(min(e[3], e[2].lmin) for e in entries)
    hi = max(max(e[4], e[2].lmax) for e in entries)
    ells = np.arange(lo, hi + 1)
    n, L = len(entries), len(ells)

    names = sorted({x for e in entries for x in e[0]})
    nm = np.array([[names.index(x) for x in e[0]] for e in entries])          # (n, 3)
    CL = np.zeros((len(names), len(names), L))
    for a, x in enumerate(names):
        for b, y in enumerate(names[a:], a):
            CL[a, b] = CL[b, a] = survey.total(cls, x, y, ells)

    # factors of leg k of spectrum p (its own role: H) and of leg s of spectrum q (its role: G), on ells
    in_range = np.array([(ells >= e[3]) & (ells <= e[4]) for e in entries], dtype=float)
    bin_of = np.array([e[2].index(ells) for e in entries])                    # (n, L), -1 outside
    inv_width = np.array([np.where(b >= 0, 1.0 / np.diff(e[2].edges)[np.maximum(b, 0)], 0.0)
                          for e, b in zip(entries, bin_of)])
    filt = np.array([[_apply(f, ells) for f in e[1]] for e in entries])       # (n, 3, L)
    H = filt.copy()
    H[:, :2] *= in_range[:, None]
    G = filt.copy()
    G[:, :2] *= (in_range * (2 * ells + 1))[:, None]
    G[:, 2] *= inv_width
    # identical profiles share their columns in the matrix products with the Wigner slab
    Hu, h_id = np.unique(H.reshape(3 * n, L), axis=0, return_inverse=True)
    Gu, g_id = np.unique(G.reshape(3 * n, L), axis=0, return_inverse=True)
    h_id, g_id = h_id.reshape(n, 3), g_id.reshape(n, 3)
    # integer id of each column: (name, H profile) of the leg of p, (name, G profile) of the leg of q
    pa = nm * len(Hu) + h_id                                   # (n, 3)
    qb = nm * len(Gu) + g_id
    n_qb = len(names) * len(Gu)

    sizes = np.array([e[2].n_bins for e in entries])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    total = offsets[-1]
    flat_bin = np.where(bin_of >= 0, offsets[:-1, None] + bin_of, total)     # (n, L); total = dropped
    l1, l2 = np.meshgrid(ells, ells, indexing="ij")
    sigmas = list(permutations(range(3)))

    def rows_of(spectra):
        """Rows of the spectra p in spectra (indices in cov, and their values); each process computes its own.

        Parameters
        ----------
        spectra : array of int
            Indices in entries of the skew spectra whose rows are computed.

        Returns
        -------
        index : array of int
            Rows of the covariance.
        cov : array, shape (len(index), n)
            Their values.
        """
        index = np.concatenate([np.arange(offsets[p], offsets[p + 1]) for p in spectra])
        local = np.full(total, -1)
        local[index] = np.arange(len(index))
        cov = np.zeros((len(index), total))
        for i, ell in enumerate(ells):
            rows = spectra[bin_of[spectra, i] >= 0]
            if len(rows) == 0:
                continue
            S = w3j_000(l1, l2, ell)**2
            # columns: leg 'free' of p paired with leg sg[free] of every q
            jobs, keys = [], []
            for p in rows:
                for sg in sigmas:
                    c = sg.index(2)                             # leg of p in the C slot of q
                    free = 0 if c == 1 else 1                   # leg summed by the matrix product
                    f2 = CL[nm[p, 2], nm[:, sg[2]], i] * H[p, 2, i] * G[:, sg[2], i] / (2 * ell + 1)
                    qs = np.nonzero(f2)[0]
                    qs = qs[qs >= p]                            # upper triangle of blocks; the rest by symmetry
                    if len(qs) == 0:
                        continue
                    keep = 1 - free                             # leg at the multipole of the result
                    # columns of the two legs of p paired with legs of q: the summed one, then the kept one
                    keys.append(pa[p, free] * n_qb + qb[qs, sg[free]])
                    keys.append(pa[p, keep] * n_qb + qb[qs, sg[keep]])
                    jobs.append((p, c, qs, f2[qs], len(keys) - 2))
            if not jobs:
                continue
            allkeys = np.concatenate(keys)
            uk, col = np.unique(allkeys, return_inverse=True)
            a, b = uk // n_qb, uk % n_qb
            cols = CL[a // len(Hu), b // len(Gu)] * Hu[a % len(Hu)] * Gu[b % len(Gu)]   # (n_columns, L)
            cols_T = np.ascontiguousarray(cols.T)                                  # (L, n_columns)
            X = S @ cols_T                                                         # (L, n_columns)
            starts = np.cumsum([0] + [len(k) for k in keys])
            # all spectra q at once for each (p, sigma)
            for p, c, qs, f2, j in jobs:
                # summed leg (matrix product) x kept leg x C legs, for every q: (L, len(qs))
                y = X[:, col[starts[j]:starts[j + 1]]] * cols_T[:, col[starts[j + 1]:starts[j + 2]]]
                y *= f2
                row = local[offsets[p] + bin_of[p, i]]
                if c == 2:                                     # both l1 and l2 of p summed: one value per q
                    np.add.at(cov[row], flat_bin[qs, i], y.sum(axis=0))
                else:                                          # l_c of p is the multipole of q: bin it
                    cov[row] += np.bincount(flat_bin[qs].T.ravel(), weights=y.ravel(), minlength=total + 1)[:total]
        return index, cov

    # the spectra p are shared among processes: each one computes the rows of its spectra
    n_jobs = min(os.cpu_count() if n_jobs is None else n_jobs, n)
    if n_jobs == 1 or Parallel is None:
        parts = [rows_of(np.arange(n))]
    else:
        parts = Parallel(n_jobs=n_jobs)(delayed(rows_of)(np.arange(k, n, n_jobs)) for k in range(n_jobs))
    cov = np.zeros((total, total))
    for index, rows in parts:
        cov[index] = rows
    norm = np.concatenate([inv_width[p][np.searchsorted(ells, entries[p][2].edges[:-1])] for p in range(n)])
    cov *= norm[:, None] / (4.0 * np.pi * survey.f_sky)
    # only the blocks q >= p were computed: mirror them; the diagonal blocks are then counted twice
    full = cov + cov.T
    for p in range(n):
        d = slice(offsets[p], offsets[p + 1])
        full[d, d] *= 0.5
    return full
