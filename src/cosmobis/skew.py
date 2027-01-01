"""Filters and skew spectra."""
from dataclasses import dataclass

import numpy as np

from . import limber
from .binning import sum_by_bin
from .bispectrum import _common_z, _group_by_z
from .kernels import Leg
from .wigner import nonzero, sorted_triplets, w3j_000


class Filter:
    """Harmonic filter W(l) applied to a map. Subclasses define __call__."""

    def __call__(self, ell):
        """Filter at the multipoles ell.

        Parameters
        ----------
        ell : array of int
            Multipoles.

        Returns
        -------
        array
            W(l).
        """
        raise NotImplementedError


@dataclass(frozen=True)
class GaussianFilter(Filter):
    """Gaussian smoothing W(l) = exp(-l (l + 1) theta^2 / 2).

    Parameters
    ----------
    theta : float
        Standard deviation of the Gaussian, in radians.
    """
    theta: float

    @classmethod
    def from_fwhm_arcmin(cls, fwhm):
        """Gaussian filter from its full width at half maximum.

        Parameters
        ----------
        cls : type
            GaussianFilter or a subclass (implicit for a classmethod).
        fwhm : float
            Full width at half maximum, in arcmin.

        Returns
        -------
        GaussianFilter
            The filter.
        """
        return cls(np.radians(fwhm / 60.0) / np.sqrt(8.0 * np.log(2.0)))

    def __call__(self, ell):
        """Filter at the multipoles ell.

        Parameters
        ----------
        ell : array of int
            Multipoles.

        Returns
        -------
        array
            W(l).
        """
        ell = np.asarray(ell, dtype=float)
        return np.exp(-ell * (ell + 1.0) * self.theta**2 / 2.0)


@dataclass(frozen=True)
class FunctionFilter(Filter):
    """Filter given by any function of the multipole.

    Parameters
    ----------
    function : callable
        W(ell), vectorised over ell.
    """
    function: object

    def __call__(self, ell):
        """Filter at the multipoles ell.

        Parameters
        ----------
        ell : array of int
            Multipoles.

        Returns
        -------
        array
            W(l).
        """
        return np.asarray(self.function(np.asarray(ell)), dtype=float)


def _apply(f, ell):
    """Filter f at ell; no filter (f None) is W = 1.

    Parameters
    ----------
    f : Filter or None
        Filter.
    ell : array of int
        Multipoles.

    Returns
    -------
    array
        W(l).
    """
    return np.ones(np.shape(ell)) if f is None else f(ell)


def skew_spectrum(model, tracers, ells, lmin, lmax, filters=(None, None, None)):
    """Skew spectrum of the product of the filtered maps A and B with the filtered map C,
    S(l) = sum_{l1, l2} (2l1+1)(2l2+1)/(4 pi) (l1 l2 l; 0 0 0)^2 W_A(l1) W_B(l2) W_C(l) B(l1, l2, l),
    with lmin <= l1, l2 <= lmax.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracers : tuple of 3 Tracer
        Tracers A, B and C.
    ells : array of int
        Multipoles l of the skew spectrum.
    lmin, lmax : int
        Range of l1 and l2.
    filters : tuple of 3 Filter or None
        Filters of A, B and C; None for no filter.

    Returns
    -------
    array, shape (len(ells),)
        S(l).
    """
    ells = np.atleast_1d(np.asarray(ells, dtype=np.int64))
    top = int(max(lmax, ells.max()))
    tables = model.limber(_common_z(tracers), top)
    fields = tuple(t.fields(model) for t in tracers)
    terms = limber.separable_terms(fields, tables, top)
    l1, l2 = np.meshgrid(np.arange(lmin, lmax + 1), np.arange(lmin, lmax + 1), indexing="ij")
    l1, l2 = l1.ravel(), l2.ravel()
    WA, WB = _apply(filters[0], l1), _apply(filters[1], l2)
    S = np.zeros(len(ells))
    for k, ell in enumerate(ells):
        keep = nonzero(l1, l2, ell)
        a, b = l1[keep], l2[keep]
        l3 = np.full(len(a), ell)
        w = w3j_000(a, b, l3)**2 * (2 * a + 1) * (2 * b + 1) / (4.0 * np.pi)
        B = limber.evaluate(terms, a, b, l3)
        if not model.matter.separable:
            B = B + limber.correction_bispectrum(fields, a, b, l3, tables, _common_z(tracers), model)
        S[k] = np.sum(w * WA[keep] * WB[keep] * B)
    return S * _apply(filters[2], ells)


class SkewKernels:
    """Part of the binned skew spectra that depends only on the binning, the range of l1, l2 and the filters,
    computed once and reused for any cosmology and any tracers.

    With w = (l1 l2 l; 0 0 0)^2 (2l1+1)(2l2+1)/(4 pi) and T an angular term of the quadratic kernel, the two arrays
    are, for the quadratic leg l and for the quadratic leg l1 (the quadratic leg l2 is the same with l1 <-> l2):

        Kc[T, W_C][b, l1, l2] = sum_(l in b) W_C(l) 2 w T,     Ka[T, W_A][l2, l] = sum_(l1) W_A(l1) 2 w T.

    Memory: n_bins x L^2 numbers per (angular term, filter of C), L the number of multipoles l1.

    Parameters
    ----------
    binning : EllBinning
        Bins of the multipole l of the skew spectra.
    lmin, lmax : int
        Range of l1 and l2.
    names : iterable of str
        Angular terms to compute; limber.angular_term_names gives those of a set of tracers.
    filters_ab : iterable of Filter or None
        Filters of the maps A and B.
    filters_c : iterable of Filter or None
        Filters of the map C.
    """

    def __init__(self, binning, lmin, lmax, names, filters_ab=(None,), filters_c=(None,)):
        self.binning, self.lmin, self.lmax = binning, lmin, lmax
        self.names = tuple(sorted(names))
        self.filters_ab, self.filters_c = set(filters_ab), set(filters_c)
        self.side = np.arange(lmin, lmax + 1)
        self.ells = np.arange(binning.lmin, binning.lmax + 1)
        self.bin_of = binning.index(self.ells)
        n_side = len(self.side)
        W_ab = {f: _apply(f, self.side) for f in self.filters_ab}
        W_c = {f: _apply(f, self.ells) for f in self.filters_c}
        self.Kc = {(n, f): np.zeros((binning.n_bins, n_side, n_side)) for n in self.names for f in self.filters_c}
        self.Ka = {(n, f): np.zeros((n_side, len(self.ells))) for n in self.names for f in self.filters_ab}
        l1, l2 = np.meshgrid(self.side, self.side, indexing="ij")
        for k, ell in enumerate(self.ells):
            keep = nonzero(l1, l2, ell)
            slab = np.zeros(l1.shape)
            a, b, c = l1[keep], l2[keep], np.full(keep.sum(), ell)
            w = 2.0 * w3j_000(a, b, c)**2 * (2 * a + 1) * (2 * b + 1) / (4.0 * np.pi)
            quadratic_l, quadratic_l1 = Leg(a, b, c, position=2), Leg(a, b, c, position=0)
            for name in self.names:
                slab[keep] = w * quadratic_l.term(name)
                for f in self.filters_c:
                    self.Kc[(name, f)][self.bin_of[k]] += W_c[f][k] * slab
                slab[keep] = w * quadratic_l1.term(name)
                for f in self.filters_ab:
                    self.Ka[(name, f)][:, k] = W_ab[f] @ slab

    @classmethod
    def for_items(cls, model, items, binning, lmin, lmax):
        """Kernels with the angular terms and filters of the skew spectra items.

        Parameters
        ----------
        cls : type
            SkewKernels or a subclass (implicit for a classmethod).
        model : Model
            Cosmology backend and matter bispectrum.
        items : list of (tuple of 3 Tracer, tuple of 3 Filter or None)
            Tracers A, B, C and their filters, for each skew spectrum.
        binning : EllBinning
            Bins of the multipole l of the skew spectra.
        lmin, lmax : int
            Range of l1 and l2.

        Returns
        -------
        SkewKernels
            Kernels for these items.
        """
        names = limber.angular_term_names(model, {t for tracers, _ in items for t in tracers})
        return cls(binning, lmin, lmax, names, {f for _, fs in items for f in fs[:2]}, {fs[2] for _, fs in items})

    def check(self, binning, lmin, lmax, names, items):
        """Raise ValueError unless these kernels cover this binning, range, angular terms and the filters of items.

        Parameters
        ----------
        binning : EllBinning
            Bins of the multipole l.
        lmin, lmax : int
            Range of l1 and l2.
        names : iterable of str
            Angular terms needed.
        items : list of (tuple of 3 Tracer, tuple of 3 Filter or None)
            Skew spectra.
        """
        if not np.array_equal(self.binning.edges, binning.edges) or (self.lmin, self.lmax) != (lmin, lmax):
            raise ValueError("the kernels were computed for another binning or range of l1, l2")
        missing = set(names) - set(self.names)
        if missing:
            raise ValueError(f"the kernels lack the angular terms {sorted(missing)}")
        if any(f[0] not in self.filters_ab or f[1] not in self.filters_ab or f[2] not in self.filters_c
               for _, f in items):
            raise ValueError("the kernels lack some of the filters")

    def binned_term(self, leg, name, filters, P_side, P_ells):
        """sum over the l of each bin of one term of the skew spectrum, as a function of z, before the Limber
        z-weights: array (n_bins, Nz).

        Parameters
        ----------
        leg : int
            Quadratic leg: 0 (A), 1 (B) or 2 (C).
        name : str
            Angular term.
        filters : tuple of 3 Filter or None
            Filters of A, B and C.
        P_side, P_ells : array
            P(k, z) at the multipoles l1 (= l2) and l, shapes (L, Nz) and (n_ells, Nz).

        Returns
        -------
        array, shape (n_bins, Nz)
            Binned term.
        """
        WA_P = _apply(filters[0], self.side)[:, None] * P_side
        WB_P = _apply(filters[1], self.side)[:, None] * P_side
        if leg == 2:                         # linear legs l1, l2: sum_(l1, l2) W_A P W_B P Kc
            return np.einsum("lz,blz->bz", WA_P, self.Kc[(name, filters[2])] @ WB_P)
        if leg == 0:                         # linear legs l2, l
            per_l = (self.Ka[(name, filters[0])].T @ WB_P) * P_ells
        else:                                # linear legs l1, l
            per_l = (self.Ka[(name, filters[1])].T @ WA_P) * P_ells
        per_l *= _apply(filters[2], self.ells)[:, None]
        return sum_by_bin(self.bin_of, per_l, self.binning.n_bins)


def binned_skew_spectra(model, items, binning, lmin, lmax, kernels=None):
    """Binned skew spectra S_b = sum_(l in b) S_l / n_b of several (tracers, filters). Each term of the tree-level
    bispectrum is summed over the multipoles with the kernels (SkewKernels) into a function of z, shared by all
    spectra with the same filters; each spectrum then weighs it with its own Limber z-weights.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    items : list of (tuple of 3 Tracer, tuple of 3 Filter or None)
        Tracers A, B, C and their filters, for each skew spectrum.
    binning : EllBinning
        Bins of the multipole l of the skew spectra.
    lmin, lmax : int
        Range of l1 and l2.
    kernels : SkewKernels, optional
        Kernels of this binning, range and filters, to reuse over several calls (e.g. cosmologies); computed here
        if not given.

    Returns
    -------
    array, shape (len(items), n_bins)
        Binned skew spectra.
    """
    if kernels is None:
        kernels = SkewKernels.for_items(model, items, binning, lmin, lmax)
    kernels.check(binning, lmin, lmax, limber.angular_term_names(model, {t for tr, _ in items for t in tr}), items)
    top = int(max(lmax, binning.lmax))
    out = np.zeros((len(items), binning.n_bins))
    # spectra sharing a redshift grid share the Limber tables and the binned terms
    fields = {}
    for idx in _group_by_z([tracers for tracers, _ in items]):
        tables = model.limber(_common_z(items[idx[0]][0]), top)
        P_side, P_ells = tables["pk"][kernels.side], tables["pk"][kernels.ells]
        terms = {}
        for n in idx:
            tracers, filters = items[n]
            f = tuple(fields.setdefault(t, t.fields(model)) for t in tracers)
            for (leg, name), wz in limber.z_weights_per_term(f, tables["weight"]).items():
                key = (leg, name, tuple(filters))
                if key not in terms:
                    terms[key] = kernels.binned_term(leg, name, filters, P_side, P_ells)
                out[n] += terms[key] @ wz
    if not model.matter.separable:
        out += _binned_skew_correction(model, items, binning, lmin, lmax)
    return out / np.diff(binning.edges)


def _binned_skew_correction(model, items, binning, lmin, lmax):
    """sum over the l of each bin of the matter correction beyond tree level to S_l, for each skew spectrum: array
    (n_items, n_bins).

    The correction to B is sum_z weight(z) correction(l1, l2, l, z), weight = correction_z_weight of the spectrum.
    The matter correction is symmetric in its three multipoles, so it is computed once per sorted triplet
    l_a <= l_b <= l_c, for all spectra (one matrix product). Each distinct value of the triplet then plays l in turn,
    the two others being (l1, l2) in both orders; the filters vanish outside the ranges of l1, l2 and l.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    items : list of (tuple of 3 Tracer, tuple of 3 Filter or None)
        Tracers A, B, C and their filters, for each skew spectrum.
    binning : EllBinning
        Bins of the multipole l of the skew spectra.
    lmin, lmax : int
        Range of l1 and l2.

    Returns
    -------
    array, shape (len(items), n_bins)
        Correction, before the division by the bin widths.
    """
    nb = binning.n_bins
    low, top = min(lmin, binning.lmin), max(lmax, binning.lmax)
    ells = np.arange(low, top + 1)
    in_side = ((ells >= lmin) & (ells <= lmax))[:, None]
    in_bins = (binning.index(ells) >= 0)[:, None]
    # filters on [low, top], indexed by l - low, zero outside the ranges of l1, l2 and l: (L, n_items)
    WA = np.stack([_apply(f[0], ells) for _, f in items], axis=1) * in_side
    WB = np.stack([_apply(f[1], ells) for _, f in items], axis=1) * in_side
    WC = np.stack([_apply(f[2], ells) for _, f in items], axis=1) * in_bins
    out = np.zeros((len(items), nb))
    for idx in _group_by_z([tracers for tracers, _ in items]):
        z = _common_z(items[idx[0]][0])
        tables = model.limber(z, top)
        weights, used = limber.correction_z_weights([[t.fields(model) for t in items[n][0]] for n in idx],
                                                    tables, model.matter.z_nodes)
        wa, wb, wc = WA[:, idx], WB[:, idx], WC[:, idx]
        for la, lb, lc in sorted_triplets(low, top):
            B = limber.matter_correction(la, lb, lc, tables, z, model, used) @ weights[used]       # (N, n_group)
            w3j2 = w3j_000(la, lb, lc)**2 / (4.0 * np.pi)
            # (l, l1, l2, whether this value of l is new): l = lb or lc only if it differs from the smaller ones
            for l, x, y, new in ((la, lb, lc, True), (lb, la, lc, lb > la), (lc, la, lb, lc > lb)):
                i, j, k = l - low, x - low, y - low
                filters = wa[j] * wb[k] + (x < y)[:, None] * wa[k] * wb[j]
                values = (new * w3j2 * (2 * x + 1) * (2 * y + 1))[:, None] * filters * wc[i] * B
                bins = np.maximum(binning.index(l), 0)            # outside the bins, wc is zero
                out[idx] += sum_by_bin(bins, values, nb).T
    return out


def binned_skew_spectrum(model, tracers, binning, lmin, lmax, filters=(None, None, None), kernels=None):
    """Skew spectrum averaged over the multipoles of each bin, S_b = sum_(l in b) S_l / n_b.

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracers : tuple of 3 Tracer
        Tracers A, B and C.
    binning : EllBinning
        Bins of the multipole l of the skew spectrum.
    lmin, lmax : int
        Range of l1 and l2.
    filters : tuple of 3 Filter or None
        Filters of A, B and C; None for no filter.
    kernels : SkewKernels, optional
        Kernels of this binning, range and filters, to reuse over several calls; computed here if not given.

    Returns
    -------
    array, shape (n_bins,)
        Binned skew spectrum.
    """
    return binned_skew_spectra(model, [(tracers, filters)], binning, lmin, lmax, kernels)[0]
