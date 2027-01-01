"""BispectrumKernels and SkewKernels: same results as the direct sums, reuse, and checks."""
import numpy as np
import pytest

import cosmobis as cb
from tests.reference.binned_direct import binned_bispectrum_direct


def test_binned_bispectra_equal_direct_sum(model, tracers):
    """Uneven bins (log, narrower last bin) and every permutation pattern of tracers.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    binning = cb.EllBinning.log(10, 157, 6)
    triples = [tuple(tracers[x] for x in t) for t in
               [(names[0],) * 3, (names[0], names[0], names[-1]), (names[-1], names[0], names[1]),
                (names[1], names[-1], names[-1])]]
    results = cb.binned_bispectra(model, triples, binning, remove_duplicates=False)
    for t, r in zip(triples, results):
        ref = binned_bispectrum_direct(model, t, binning)
        np.testing.assert_allclose(r.values, ref[tuple(r.bins.T)], rtol=1e-10)
        assert np.all(np.isnan(np.delete(ref.ravel(), np.ravel_multi_index(tuple(r.bins.T), ref.shape))))


def test_bispectrum_kernels_reused_and_checked(model, tracers):
    """BispectrumKernels give the same values when reused, and reject another binning or terms.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    binning = cb.EllBinning.linear(20, 90, 15)
    triples = [(tracers[names[0]], tracers[names[-1]], tracers[names[-1]])]
    kernels = cb.BispectrumKernels.for_tracers(model, triples, binning)
    a = cb.binned_bispectra(model, triples, binning, kernels=kernels)[0]
    b = cb.binned_bispectra(model, triples, binning)[0]
    np.testing.assert_array_equal(a.values, b.values)
    with pytest.raises(ValueError, match="binning"):
        cb.binned_bispectra(model, triples, cb.EllBinning.linear(20, 90, 10), kernels=kernels)
    with pytest.raises(ValueError, match="angular terms"):
        cb.binned_bispectra(model, triples, binning, kernels=cb.BispectrumKernels(binning, ["F2"]))


def test_skew_kernels_reused_and_checked(model, tracers):
    """SkewKernels give the same values when reused, and reject other settings.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    f = cb.GaussianFilter(0.02)
    items = [((tracers[names[0]], tracers[names[0]], tracers[names[-1]]), (f, None, None))]
    binning = cb.EllBinning.linear(12, 100, 20)
    kernels = cb.SkewKernels.for_items(model, items, binning, 10, 90)
    a = cb.binned_skew_spectra(model, items, binning, 10, 90, kernels=kernels)
    np.testing.assert_array_equal(a, cb.binned_skew_spectra(model, items, binning, 10, 90))
    with pytest.raises(ValueError, match="range"):
        cb.binned_skew_spectra(model, items, binning, 10, 80, kernels=kernels)
    with pytest.raises(ValueError, match="filters"):
        cb.binned_skew_spectra(model, [(items[0][0], (None, None, f))], binning, 10, 90, kernels=kernels)


def test_datavector_reuses_kernels(model, tracers):
    """DataVector.compute keeps its kernels and reuses them on a second call.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    binning = cb.EllBinning.linear(20, 80, 20)
    dv = cb.DataVector()
    dv.add_bispectra([(tracers[names[0]],) * 3], binning)
    dv.add_skew_spectra([(tracers[names[0]], tracers[names[0]], tracers[names[-1]])], binning, 20, 80)
    first = dv.compute(model, None)
    kernels = dict(dv.kernels)
    np.testing.assert_array_equal(dv.compute(model, None), first)
    assert all(dv.kernels[k] is v for k, v in kernels.items()) and len(kernels) == 2
