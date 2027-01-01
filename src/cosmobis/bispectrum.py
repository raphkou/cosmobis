"""Unbinned and binned angular bispectra."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from . import limber
from .binning import sum_by_bin
from .kernels import LEG_ORDER, Leg
from .wigner import gaunt_weight, sorted_triplets, triplets


def _common_z(tracers):
    """Redshift grid shared by all tracers; ValueError if they differ.

    Parameters
    ----------
    tracers : sequence of Tracer
        Tracers to check.

    Returns
    -------
    array
        The common redshift grid.
    """
    z = tracers[0].z
    if any(t.z is not z and not np.array_equal(t.z, z) for t in tracers[1:]):
        raise ValueError("all tracers must share the same redshift grid")
    return z


def _group_by_z(tracer_lists):
    """Indices of the tracer lists that share a redshift grid, as a list of lists.

    Parameters
    ----------
    tracer_lists : list of sequence of Tracer
        Tracers of each bispectrum or skew spectrum.

    Returns
    -------
    list of list of int
        Indices of the tracer lists, one list per redshift grid.
    """
    groups = {}
    for n, tracers in enumerate(tracer_lists):
        groups.setdefault(_common_z(tracers).tobytes(), []).append(n)
    return list(groups.values())


def bispectrum(model, tracers, l1, l2, l3, method="auto"):
    """Angular bispectrum B(l1, l2, l3) of three tracers, in the Limber approximation.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracers : tuple of 3 Tracer
        Tracers of the legs l1, l2, l3.
    l1, l2, l3 : array of int
        Multipoles of the triplets, same length.
    method : str
        'separable' (fast, tree level), 'generic' (any matter model) or 'auto'.

    Returns
    -------
    array, shape (N,)
        Reduced bispectrum b(l1, l2, l3) (no Gaunt factor).
    """
    l1, l2, l3 = (np.atleast_1d(np.asarray(l, dtype=np.int64)) for l in (l1, l2, l3))
    z = _common_z(tracers)
    tables = model.limber(z, int(max(l1.max(), l2.max(), l3.max())))
    fields = tuple(t.fields(model) for t in tracers)
    if method == "auto":
        method = "separable" if model.matter.separable else "generic"
    if method == "separable":
        terms = limber.separable_terms(fields, tables, int(max(l1.max(), l2.max(), l3.max())))
        return limber.evaluate(terms, l1, l2, l3)
    return limber.generic(fields, l1, l2, l3, tables, z, model)


@dataclass(frozen=True, eq=False)
class BinnedBispectrum:
    """Binned bispectrum of one tracer triple.

    Parameters
    ----------
    tracers : tuple of 3 Tracer
        Tracers of the legs.
    bins : array of int, shape (n, 3)
        Bin indices (b1, b2, b3) of each value.
    values : array, shape (n,)
        Mode-weighted mean sum(w B) / sum(w) over the triplets of each bin, w the Gaunt weight.
    weight_sum : array, shape (n,)
        sum(w) over the triplets of each bin.
    n_triplets : array of int, shape (n,)
        Number of non-zero triplets in each bin.
    """
    tracers: tuple
    bins: np.ndarray
    values: np.ndarray
    weight_sum: np.ndarray
    n_triplets: np.ndarray


class BispectrumKernels:
    """Part of the binned bispectra that depends only on the binning, computed once and reused for any cosmology
    and any tracers.

    The tree-level bispectrum is a sum of terms 2 T(l_a, l_b, l_c) G(l_a, l_b), with T an angular term of the
    quadratic kernel of leg c and G = sum_z w P(k_a) P(k_b) (limber.separable_terms). Summed over a bin triple with
    the Gaunt weight w(l1, l2, l3), each term is sum_(l_a in b_a, l_b in b_b) G(l_a, l_b) K_T[b_c, l_a, l_b], with

        K_T[b_c, l_a, l_b] = sum_(l_c in b_c) w(l_a, l_b, l_c) T(l_a, l_b, l_c),

    the same array whichever leg is quadratic. Memory: n_bins x L^2 numbers per angular term, L the number of
    multipoles.

    Parameters
    ----------
    binning : EllBinning
        Multipole bins, shared by the three legs.
    names : iterable of str
        Angular terms to compute ('F2', 'delta2', 's2', 'tatt_t'); limber.angular_term_names gives those of a set
        of tracers.
    """

    def __init__(self, binning, names):
        nb, lmin, n_ell = binning.n_bins, binning.lmin, binning.lmax - binning.lmin + 1
        self.binning = binning
        self.names = tuple(sorted(names))
        self.K = {name: np.zeros((nb, n_ell, n_ell)) for name in self.names}
        self.weight_sum = np.zeros((nb, nb, nb))
        self.n_triplets = np.zeros((nb, nb, nb), dtype=np.int64)
        # each chunk has a fixed first multipole: it plays the quadratic leg c, the two others the linear legs a, b
        for lc, la, lb in triplets(lmin, binning.lmax):
            w = gaunt_weight(la, lb, lc)
            triangle = Leg(la, lb, lc, position=2)
            bc = binning.index(lc[0])
            for name in self.names:
                self.K[name][bc, la - lmin, lb - lmin] += w * triangle.term(name)
            ba, bb = binning.index(la), binning.index(lb)
            np.add.at(self.weight_sum, (bc, ba, bb), w)
            np.add.at(self.n_triplets, (bc, ba, bb), 1)

    @classmethod
    def for_tracers(cls, model, tracer_triples, binning):
        """Kernels with the angular terms of the tracers.

        Parameters
        ----------
        cls : type
            BispectrumKernels or a subclass (implicit for a classmethod).
        model : Model
            Cosmology backend and matter bispectrum.
        tracer_triples : list of tuple of 3 Tracer
            Tracers of the bispectra.
        binning : EllBinning
            Multipole bins, shared by the three legs.

        Returns
        -------
        BispectrumKernels
            Kernels of this binning with the angular terms of the tracers.
        """
        return cls(binning, limber.angular_term_names(model, {t for tr in tracer_triples for t in tr}))

    def check(self, binning, names):
        """Raise ValueError unless these kernels have this binning and these angular terms.

        Parameters
        ----------
        binning : EllBinning
            Multipole bins.
        names : iterable of str
            Angular terms needed.
        """
        if not np.array_equal(self.binning.edges, binning.edges):
            raise ValueError("the kernels were computed for another binning")
        missing = set(names) - set(self.names)
        if missing:
            raise ValueError(f"the kernels lack the angular terms {sorted(missing)}")

    def binned_sum(self, terms):
        """sum over the triplets of each bin triple of w B, for the terms of limber.separable_terms; array
        (n_bins, n_bins, n_bins) indexed by the bins of l1, l2, l3.

        Parameters
        ----------
        terms : list
            Output of limber.separable_terms, with lmax at least that of the binning.

        Returns
        -------
        array, shape (n_bins, n_bins, n_bins)
            sum of w B over each bin triple.
        """
        lmin, lmax = self.binning.lmin, self.binning.lmax
        starts = self.binning.edges[:-1] - lmin
        out = np.zeros(self.weight_sum.shape)
        for i, name, G in terms:
            a, b, c = LEG_ORDER[i]
            X = self.K[name] * G[None, lmin:lmax + 1, lmin:lmax + 1]
            S = np.add.reduceat(np.add.reduceat(X, starts, axis=1), starts, axis=2)     # bins of legs (c, a, b)
            out += 2.0 * np.transpose(S, [(c, a, b).index(leg) for leg in range(3)])
        return out


def binned_bispectra(model, tracer_triples, binning, remove_duplicates=True, kernels=None):
    """Binned bispectra of several tracer triples.

    The value of a bin is the mean of B weighted by w = (l1 l2 l3; 0 0 0)^2 (2l1+1)(2l2+1)(2l3+1) / (4 pi),
    over the non-zero triplets with l1, l2, l3 in its three multipole bins.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracer_triples : list of tuple of 3 Tracer
        Tracers of the legs l1, l2, l3, for each bispectrum.
    binning : EllBinning
        Multipole bins, shared by the three legs.
    remove_duplicates : bool
        Keep one bin triple among those equal under a permutation of identical tracers.
    kernels : BispectrumKernels, optional
        Kernels of this binning, to reuse over several calls (e.g. cosmologies); computed here if not given.

    Returns
    -------
    list of BinnedBispectrum
        One per tracer triple, in the same order.
    """
    nb, lmax = binning.n_bins, binning.lmax
    if kernels is None:
        kernels = BispectrumKernels.for_tracers(model, tracer_triples, binning)
    kernels.check(binning, limber.angular_term_names(model, {t for tr in tracer_triples for t in tr}))
    wB = []
    for tracers in tracer_triples:
        tables = model.limber(_common_z(tracers), lmax)
        terms = limber.separable_terms(tuple(t.fields(model) for t in tracers), tables, lmax)
        wB.append(kernels.binned_sum(terms).ravel())
    if not model.matter.separable:
        for k, correction in enumerate(_binned_correction(model, tracer_triples, binning)):
            wB[k] += correction
    w_sum, n = kernels.weight_sum.ravel(), kernels.n_triplets.ravel()
    filled = np.flatnonzero(n > 0)
    bins = np.stack(np.unravel_index(filled, (nb, nb, nb)), axis=1)
    out = []
    for k, tracers in enumerate(tracer_triples):
        keep = np.ones(len(filled), dtype=bool)
        if remove_duplicates:
            names = [t.name for t in tracers]
            seen = set()
            for j, b in enumerate(bins):
                key = tuple(sorted(zip(names, b)))
                keep[j] = key not in seen
                seen.add(key)
        f = filled[keep]
        out.append(BinnedBispectrum(tuple(tracers), bins[keep], wB[k][f] / w_sum[f], w_sum[f], n[f]))
    return out


def _binned_correction(model, tracer_triples, binning):
    """sum over the triplets of each bin triple of w x (matter correction beyond tree level), for each tracer triple:
    list of flat arrays of n_bins^3, indexed by the bins of l1, l2, l3.

    The correction of a tracer triple is sum_z weight(z) correction(l1, l2, l3, z), with weight = correction_z_weight,
    and the matter correction is symmetric in (l1, l2, l3): it is computed once per sorted triplet and redshift, for
    all tracer triples (one matrix product), then added to the bins of each distinct ordering of the triplet.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracer_triples : list of tuple of 3 Tracer
        Tracers of the legs l1, l2, l3, for each bispectrum.
    binning : EllBinning
        Multipole bins, shared by the three legs.

    Returns
    -------
    list of array, shape (n_bins^3,)
        sum of w x correction over each bin triple, one per tracer triple.
    """
    nb = binning.n_bins
    out = [np.zeros(nb**3) for _ in tracer_triples]
    for idx in _group_by_z(tracer_triples):          # tracer triples sharing a redshift grid share the correction
        z = _common_z(tracer_triples[idx[0]])
        tables = model.limber(z, binning.lmax)
        weights, used = limber.correction_z_weights([[t.fields(model) for t in tracer_triples[n]] for n in idx],
                                                    tables, model.matter.z_nodes)
        for l1, l2, l3 in sorted_triplets(binning.lmin, binning.lmax):
            wB = (gaunt_weight(l1, l2, l3)[:, None]
                  * (limber.matter_correction(l1, l2, l3, tables, z, model, used) @ weights[used]))
            # each distinct ordering once: 6 orderings, of which 6, 3 or 1 are distinct
            n_orderings = np.where((l1 == l2) & (l2 == l3), 1, np.where((l1 == l2) | (l2 == l3), 3, 6))
            wB *= (n_orderings / 6.0)[:, None]
            bins = (binning.index(l1), binning.index(l2), binning.index(l3))
            for a, b, c in permutations(range(3)):
                summed = sum_by_bin((bins[a] * nb + bins[b]) * nb + bins[c], wB, nb**3)     # (n_bins^3, n_triples)
                for j, n in enumerate(idx):
                    out[n] += summed[:, j]
    return out


def binned_bispectrum(model, tracers, binning, remove_duplicates=True, kernels=None):
    """Binned bispectrum of one tracer triple; see binned_bispectra.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracers : tuple of 3 Tracer
        Tracers of the legs l1, l2, l3.
    binning : EllBinning
        Multipole bins, shared by the three legs.
    remove_duplicates : bool
        Keep one bin triple among those equal under a permutation of identical tracers.
    kernels : BispectrumKernels, optional
        Kernels of this binning, to reuse over several calls; computed here if not given.

    Returns
    -------
    BinnedBispectrum
        Binned bispectrum of the triple.
    """
    return binned_bispectra(model, [tracers], binning, remove_duplicates, kernels)[0]
