import numpy as np

import cosmobis as cb


def test_2pt_against_direct(tracers, cls, survey):
    """Gaussian power spectrum covariance equals sum_l (2l+1) [C^AC C^BD + C^AD C^BC] / (f_sky N_b N_b'),
    summed element by element.

    Parameters
    ----------
    tracers : dict
        {label: Tracer} of the setup (fixture).
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    names = list(tracers)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i:]][:6]
    binnings = [cb.EllBinning.linear(10, 60, 1), cb.EllBinning.linear(20, 99, 20)]
    spectra = [(a, b, binning) for binning in binnings for a, b in pairs]
    rows = [(a, b, binning.ells(k)) for a, b, binning in spectra for k in range(binning.n_bins)]
    C = lambda x, y, l: survey.total(cls, x, y, np.array([l]))[0]
    ref = np.zeros((len(rows), len(rows)))
    for i, (a, b, ls) in enumerate(rows):
        for j, (c, d, ms) in enumerate(rows):
            for l in set(ls) & set(ms):
                ref[i, j] += (2 * l + 1) * (C(a, c, l) * C(b, d, l) + C(a, d, l) * C(b, c, l))
            ref[i, j] /= survey.f_sky * np.sum(2 * ls + 1) * np.sum(2 * ms + 1)
    np.testing.assert_allclose(cb.covariance.gaussian_2pt(spectra, cls, survey), ref, rtol=1e-10,
                               atol=1e-12 * np.abs(ref).max())


def test_2pt_wide_bins_is_average(cls, survey):
    """Covariance of a wide bin is the (2l+1)-weighted average of the per-l covariance.

    Parameters
    ----------
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    fine = cb.covariance.gaussian_2pt([("G0", "S0", cb.EllBinning.linear(20, 59, 1))], cls, survey)
    wide = cb.covariance.gaussian_2pt([("G0", "S0", cb.EllBinning.linear(20, 59, 20))], cls, survey)
    ell = np.arange(20, 40)
    w = (2 * ell + 1) / np.sum(2 * ell + 1)
    np.testing.assert_allclose(wide[0, 0], w @ fine[:20, :20] @ w, rtol=1e-12)


def test_3pt_against_direct(tracers, cls, survey):
    """Gaussian bispectrum covariance equals the triplet-by-triplet sum, for all bin triples of a few tracers.

    Parameters
    ----------
    tracers : dict
        {label: Tracer} of the setup (fixture).
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    binning = cb.EllBinning.linear(10, 49, 15)
    g, s = "G0", "S1"
    entries = [(names, bins, binning) for names in ((g, g, g), (g, s, s), (s, g, s))
               for bins in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2), (0, 2, 2))]
    fast = cb.covariance.gaussian_3pt(entries, cls, survey)
    np.testing.assert_allclose(fast, _gaussian_3pt_direct(entries, cls, survey), rtol=1e-10,
                               atol=1e-12 * np.abs(fast).max())


def test_datavector_end_to_end(model, tracers, cls, survey):
    """DataVector values, covariance and labels are consistent.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    g0, s0, s1 = tracers["G0"], tracers["S0"], tracers["S1"]
    dv = cb.DataVector()
    dv.add_cls([(g0, g0), (g0, s1), (s0, s1)], cb.EllBinning.linear(20, 150, 10))
    dv.add_bispectra([(g0, g0, g0), (g0, s0, s1)], cb.EllBinning.linear(20, 120, 50))
    dv.add_skew_spectra([(g0, g0, s1)], cb.EllBinning.linear(20, 120, 50), 20, 120,
                        (cb.GaussianFilter(0.01), cb.GaussianFilter(0.01), None))
    values = dv.compute(model, cls)
    cov = cb.covariance.covariance(dv, cls, survey)
    labels = dv.labels()
    assert cov.shape == (len(values), len(values)) == (len(labels), len(labels))
    assert len(set(labels)) == len(labels)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_skew_separable_equals_direct(cls, survey):
    """Separable skew covariance equals the direct sum, with 1 and 2 jobs.

    Parameters
    ----------
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    from tests.reference.skew_direct import gaussian_skew_direct
    f = cb.GaussianFilter(0.015)
    entries = [(("G0", "G0", "S1"), (f, f, None), cb.EllBinning(np.arange(10, 201, 25)), 10, 199),
               (("S0", "S1", "G1"), (None, f, f), cb.EllBinning.linear(30, 150, 15), 20, 160),
               (("G1", "S0", "S0"), (f, None, None), cb.EllBinning.log(15, 180, 5), 15, 180)]
    direct = gaussian_skew_direct(entries, cls, survey)
    for n_jobs in (1, 2):
        np.testing.assert_allclose(cb.covariance.gaussian_skew(entries, cls, survey, n_jobs=n_jobs), direct,
                                   rtol=1e-12, atol=1e-13 * np.abs(direct).max())


def _gaussian_3pt_direct(entries, cls, survey):
    """Triplet-by-triplet Gaussian covariance of binned bispectra (slow reference).

    Parameters
    ----------
    entries : list of (tuple of 3 str, tuple of 3 int, EllBinning)
        Tracer names, bins and binning of each bispectrum.
    cls : Cls
        Signal power spectra.
    survey : Survey
        Sky fraction and noise.
    """
    from itertools import permutations, product
    from cosmobis.wigner import gaunt_weight
    n = len(entries)
    trip = []
    for names, bins, binning in entries:
        ls = list(product(*[binning.ells(b) for b in bins]))
        w = np.array([gaunt_weight(*l) for l in ls])
        trip.append((names, ls, w, {l: k for k, l in enumerate(ls)}))
    cov = np.zeros((n, n))
    for p in range(n):
        for q in range(n):
            u, lp, wp, _ = trip[p]
            v, _, wq, index_q = trip[q]
            for t in permutations(range(3)):
                for l, w in zip(lp, wp):
                    lq = [None] * 3
                    for j in range(3):
                        lq[t[j]] = l[j]
                    if w == 0 or tuple(lq) not in index_q:
                        continue
                    cov[p, q] += w * np.prod([survey.total(cls, u[j], v[t[j]], np.array([l[j]]))[0]
                                              for j in range(3)])
            cov[p, q] /= survey.f_sky * wp.sum() * wq.sum()
    return cov


def test_3pt_mixed_binnings(cls, survey):
    """Bins of different binnings are correlated through the multipoles they share.

    Parameters
    ----------
    cls : Cls
        Power spectra of the setup (fixture).
    survey : Survey
        Sky fraction and noise (fixture).
    """
    names = sorted({a for a, _ in cls.spectra})[:2]
    a, b = names
    wide = cb.EllBinning(np.array([10, 30, 50, 70]))
    narrow = cb.EllBinning(np.array([10, 20, 30, 45, 60]))
    prefix = cb.EllBinning(np.array([10, 30, 50]))
    entries = [((a, a, b), (0, 1, 2), wide), ((a, b, b), (1, 1, 2), wide), ((b, a, a), (1, 0, 1), prefix),
               ((a, a, a), (0, 0, 1), prefix), ((a, b, a), (1, 2, 3), narrow), ((b, b, a), (0, 2, 3), narrow),
               ((a, a, a), (1, 1, 1), wide), ((a, a, a), (1, 1, 1), prefix)]
    fast = cb.covariance.gaussian_3pt(entries, cls, survey)
    np.testing.assert_allclose(fast, _gaussian_3pt_direct(entries, cls, survey), rtol=1e-10,
                               atol=1e-12 * np.abs(fast).max())
    assert fast[0, 4] != 0.0 and fast[6, 7] != 0.0                 # shared multipoles across binnings
    np.testing.assert_allclose(fast[6], fast[7], rtol=1e-12)        # same bin from two binnings
