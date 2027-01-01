import numpy as np

import cosmobis as cb

def test_binned_mean_is_weighted_average(model, tracers):
    """A binned value is the Gaunt-weighted average of the unbinned bispectrum in the bin.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    binning = cb.EllBinning.linear(40, 80, 20)
    t = (tracers["G0"], tracers["S0"], tracers["S1"])
    r = cb.binned_bispectrum(model, t, binning, remove_duplicates=False)
    k = 3
    ls = [binning.ells(b) for b in r.bins[k]]
    l1, l2, l3 = (x.ravel() for x in np.meshgrid(*ls, indexing="ij"))
    w = cb.wigner.gaunt_weight(l1, l2, l3)
    nz = w > 0
    B = cb.bispectrum(model, t, l1[nz], l2[nz], l3[nz])
    np.testing.assert_allclose(r.values[k], np.sum(w[nz] * B) / np.sum(w[nz]), rtol=1e-12)
    assert r.n_triplets[k] == nz.sum()


def test_skew_against_direct_sum(model, tracers):
    """skew_spectrum equals its definition, sum_(l1, l2) (2l1+1)(2l2+1)/(4 pi) (l1 l2 l; 0 0 0)^2 W_A W_B W_C b.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    lmin, lmax = 10, 80
    f, g = cb.GaussianFilter(0.02), cb.GaussianFilter(0.04)
    ells = np.array([15, 40, 77])
    for labels, filters in ((("G0", "G0", "S1"), (f, f, None)), (("S0", "G1", "S1"), (None, g, f))):
        t = tuple(tracers[x] for x in labels)
        W = [(lambda l: np.ones(len(l))) if h is None else h for h in filters]
        l1, l2 = (x.ravel() for x in np.meshgrid(np.arange(lmin, lmax + 1), np.arange(lmin, lmax + 1), indexing="ij"))
        ref = []
        for l in ells:
            l3 = np.full(len(l1), l)
            w3j2 = cb.wigner.w3j_000(l1, l2, l3)**2
            keep = w3j2 > 0
            b = cb.bispectrum(model, t, l1[keep], l2[keep], l3[keep])
            ref.append(np.sum((2 * l1[keep] + 1) * (2 * l2[keep] + 1) / (4 * np.pi) * w3j2[keep]
                              * W[0](l1[keep]) * W[1](l2[keep]) * W[2](l3[keep]) * b))
        np.testing.assert_allclose(cb.skew_spectrum(model, t, ells, lmin, lmax, filters), ref, rtol=1e-10)


def test_gaussian_filter_fwhm():
    """GaussianFilter.from_fwhm_arcmin converts the FWHM to the standard deviation."""
    f = cb.GaussianFilter.from_fwhm_arcmin(60.0)
    sigma = np.radians(1.0) / np.sqrt(8 * np.log(2))
    np.testing.assert_allclose(f(100), np.exp(-100 * 101 * sigma**2 / 2))


def test_cls_container_binning():
    """Cls.binned averages the C_l with 2l+1 weights."""
    ells = np.arange(2, 30)
    cls = cb.Cls(ells, {("a", "b"): ells**-2.0})
    binning = cb.EllBinning.linear(2, 29, 7)
    ell = binning.ells(1)
    np.testing.assert_allclose(cls.binned("b", "a", binning)[1], np.sum((2 * ell + 1) * ell**-2.0) / np.sum(2 * ell + 1))


def test_batched_skew_equals_unbinned_average(model, tracers):
    """binned_skew_spectra (one pass) equals the bin average of skew_spectrum, for several tracers and filters.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    f, g = cb.GaussianFilter(0.02), cb.GaussianFilter(0.05)
    items = [((tracers[names[0]], tracers[names[0]], tracers[names[-1]]), (f, f, None)),
             ((tracers[names[-1]], tracers[names[1]], tracers[names[0]]), (None, g, f)),
             ((tracers[names[1]], tracers[names[-1]], tracers[names[-1]]), (g, None, g)),
             ((tracers[names[0]], tracers[names[0]], tracers[names[-1]]), (g, g, None))]
    binning = cb.EllBinning.linear(12, 150, 23)
    batched = cb.binned_skew_spectra(model, items, binning, lmin=10, lmax=120)
    ells = np.arange(binning.lmin, binning.lmax + 1)
    for (t, filt), b in zip(items, batched):
        S = cb.skew_spectrum(model, t, ells, 10, 120, filt)
        ref = np.bincount(binning.index(ells), weights=S) / np.diff(binning.edges)
        np.testing.assert_allclose(b, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
