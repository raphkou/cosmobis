import numpy as np
import pytest

import cosmobis as cb
from cosmobis.matter.bihalofit import bihalofit_bispectrum
from cosmobis.matter.tree import tree_bispectrum
from tests.reference.bispectrum_direct import window


@pytest.fixture(scope="module")
def bihalofit_model(model):
    """Model with the BiHalofit matter bispectrum on the synthetic cosmology.

    Parameters
    ----------
    model : Model
        Synthetic tree-level model (fixture).
    """
    return cb.Model(model.backend, cb.matter.BiHalofit())


def _plain(tracer):
    """Tracer without photo-z shift and stretch, IA, shear bias or magnification.

    Parameters
    ----------
    tracer : NumberCounts or Shear
        Tracer.
    """
    if isinstance(tracer, cb.Shear):
        return tracer.replace(dz=0.0, stretch=1.0, ia=None, m=0.0)
    return tracer.replace(dz=0.0, stretch=1.0, s_mag=None)


def test_formula_reference_values():
    """bihalofit_bispectrum reproduces values of the implementation the port was made from."""
    k1 = np.array([0.05, 0.3, 1.0, 2.0, 0.5])
    k2 = np.array([0.05, 0.25, 0.6, 2.0, 0.5])
    k3 = np.array([0.05, 0.4, 0.5, 0.2, 0.99])
    P = lambda k: 2e4 * k / (1 + (k / 0.02)**2.6)
    args = (np.array([4.0, 4.0, 1.7, 0.4, 4.0]), np.array([-1.7, -1.7, -1.95, -2.3, -1.7]),
            np.array([0.8, 0.8, 0.49, 0.25, 0.8]), np.array([0.31, 0.31, 0.78, 0.97, 0.31]), 0.674, 0.965)
    ref = [7.4512176425587445e+07, 2.2985041243888810e+07, 3.1017908189694252e+05, 5.6033086280929786e+02,
           1.0199392455923654e+07]
    np.testing.assert_allclose(bihalofit_bispectrum(k1, k2, k3, P(k1), P(k2), P(k3), *args), ref, rtol=1e-13)


def test_z_parameters(model):
    """sigma_8(0) and Omega_m(0) of the synthetic cosmology; sigma(r_sigma) = 1 and n_eff = -3 - dln sigma^2 / dln R
    for a Gaussian filter, by finite differences.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    """
    from tests.reference.synthetic import OMEGA_M, SIGMA8
    backend, bihalofit = model.backend, cb.matter.BiHalofit()
    z = np.array([0.0, 1.0, 2.5])
    p = bihalofit.z_parameters(z, backend)
    np.testing.assert_allclose(p["sigma8_z"][0], SIGMA8, rtol=2e-3)
    np.testing.assert_allclose(p["omega_m_z"][0], OMEGA_M, rtol=1e-6)
    k = np.logspace(-4, 3, 20000)
    for i in range(len(z)):
        delta2 = k**3 * backend.pk(k, z[i]) / (2 * np.pi**2)
        sigma2 = lambda R: np.trapezoid(delta2 * np.exp(-(k * R)**2), np.log(k))
        R, eps = p["r_sigma"][i], 1e-4
        np.testing.assert_allclose(sigma2(R), 1.0, rtol=2e-3)
        slope = (np.log(sigma2(R * (1 + eps))) - np.log(sigma2(R * (1 - eps)))) / (np.log1p(eps) - np.log1p(-eps))
        np.testing.assert_allclose(p["n_eff"][i], -3 - slope, rtol=1e-3)


def test_bispectrum_against_direct_sum(model, bihalofit_model, tracers):
    """bispectrum with BiHalofit = tree level + sum_z dz H^2 / chi^4 W_1 W_2 W_3 (B_BiHalofit - B_tree)(k_i), with the
    windows of the reference implementation (galaxies b1 n(z), shear the lensing efficiency).

    Parameters
    ----------
    model : Model
        Synthetic tree-level model (fixture).
    bihalofit_model : Model
        Same cosmology with BiHalofit (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    backend = model.backend
    names = list(tracers)
    l1, l2, l3 = np.array([20, 100, 300, 250]), np.array([30, 100, 280, 40]), np.array([40, 100, 200, 260])
    for labels in ((names[0], names[0], names[-1]), (names[-1], names[-2], names[-1])):
        t = tuple(_plain(tracers[x]) for x in labels)
        z = t[0].z
        chi, Hz = backend.chi(z), backend.H(z)
        dz = np.gradient(z)
        dz[0], dz[-1] = dz[0] / 2, dz[-1] / 2
        W = np.prod([window(x, backend) for x in t], axis=0)
        p = cb.matter.BiHalofit().z_parameters(z, backend)
        ref = np.zeros(len(l1))
        for i in range(len(z)):
            k = [(l + 0.5) / chi[i] for l in (l1, l2, l3)]
            P = [backend.pk(x, z[i]) for x in k]
            correction = (bihalofit_bispectrum(*k, *P, p["r_sigma"][i], p["n_eff"][i], p["sigma8_z"][i],
                                               p["omega_m_z"][i], p["h"], backend.n_s) - tree_bispectrum(*k, *P))
            ref += dz[i] * Hz[i]**2 / chi[i]**4 * W[i] * correction
        difference = cb.bispectrum(bihalofit_model, t, l1, l2, l3) - cb.bispectrum(model, t, l1, l2, l3)
        np.testing.assert_allclose(difference, ref, rtol=2e-3, err_msg=str(labels))


def test_binned_against_direct_sum(bihalofit_model, tracers):
    """binned_bispectra with BiHalofit equal the Gaunt-weighted bin means of the unbinned bispectrum.

    Parameters
    ----------
    bihalofit_model : Model
        Synthetic cosmology with BiHalofit (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    triples = [(tracers[names[0]], tracers[names[-1]], tracers[names[1]]),
               (tracers[names[-1]], tracers[names[-1]], tracers[names[-2]])]
    binning = cb.EllBinning.linear(10, 60, 13)
    nb = binning.n_bins
    results = cb.binned_bispectra(bihalofit_model, triples, binning, remove_duplicates=False)
    for t, r in zip(triples, results):
        wB, w_sum = np.zeros(nb**3), np.zeros(nb**3)
        for l1, l2, l3 in cb.wigner.triplets(binning.lmin, binning.lmax):
            flat = (binning.index(l1) * nb + binning.index(l2)) * nb + binning.index(l3)
            w = cb.wigner.gaunt_weight(l1, l2, l3)
            w_sum += np.bincount(flat, weights=w, minlength=nb**3)
            wB += np.bincount(flat, weights=w * cb.bispectrum(bihalofit_model, t, l1, l2, l3), minlength=nb**3)
        flat = (r.bins[:, 0] * nb + r.bins[:, 1]) * nb + r.bins[:, 2]
        np.testing.assert_allclose(r.values, wB[flat] / w_sum[flat], rtol=1e-10)


def test_skew_against_direct_sum(bihalofit_model, tracers):
    """skew_spectrum with BiHalofit equals its definition, and binned_skew_spectra the bin means of skew_spectrum.

    Parameters
    ----------
    bihalofit_model : Model
        Synthetic cosmology with BiHalofit (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    lmin, lmax = 10, 50
    f, g = cb.GaussianFilter(0.02), cb.GaussianFilter(0.05)
    items = [((tracers[names[0]], tracers[names[0]], tracers[names[-1]]), (f, f, None)),
             ((tracers[names[-1]], tracers[names[1]], tracers[names[0]]), (None, g, f))]
    binning = cb.EllBinning.linear(12, 70, 15)
    ells = np.arange(binning.lmin, binning.lmax + 1)
    l1, l2 = (x.ravel() for x in np.meshgrid(np.arange(lmin, lmax + 1), np.arange(lmin, lmax + 1), indexing="ij"))
    batched = cb.binned_skew_spectra(bihalofit_model, items, binning, lmin, lmax)
    for (t, filters), b in zip(items, batched):
        W = [(lambda l: np.ones(len(l))) if h is None else h for h in filters]
        S = cb.skew_spectrum(bihalofit_model, t, ells, lmin, lmax, filters)
        for ell, value in list(zip(ells, S))[::17]:
            l3 = np.full(len(l1), ell)
            w3j2 = cb.wigner.w3j_000(l1, l2, l3)**2
            keep = w3j2 > 0
            a, c = l1[keep], l2[keep]
            B = cb.bispectrum(bihalofit_model, t, a, c, l3[keep])
            ref = np.sum((2 * a + 1) * (2 * c + 1) / (4 * np.pi) * w3j2[keep] * W[0](a) * W[1](c) * W[2](l3[keep]) * B)
            np.testing.assert_allclose(value, ref, rtol=1e-10)
        mean = np.bincount(binning.index(ells), weights=S) / np.diff(binning.edges)
        np.testing.assert_allclose(b, mean, rtol=1e-10, atol=1e-12 * np.abs(mean).max())


def test_redshift_nodes(model, tracers):
    """Binned bispectra and skew spectra with the correction on redshift nodes agree with the correction at every
    redshift, relative to the correction itself.

    Parameters
    ----------
    model : Model
        Synthetic tree-level model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    names = list(tracers)
    triples = [(tracers[names[0]],) * 3, (tracers[names[0]], tracers[names[-1]], tracers[names[-1]]),
               (tracers[names[-1]],) * 3]
    binning = cb.EllBinning.linear(10, 80, 15)
    tree = [r.values for r in cb.binned_bispectra(model, triples, binning)]
    skew_items = [(t, (None, None, None)) for t in triples]
    skew_tree = cb.binned_skew_spectra(model, skew_items, binning, 10, 80)
    results = {}
    for z_nodes in (None, 100):
        nodes_model = cb.Model(model.backend, cb.matter.BiHalofit(z_nodes=z_nodes))
        results[z_nodes] = ([r.values for r in cb.binned_bispectra(nodes_model, triples, binning)],
                            cb.binned_skew_spectra(nodes_model, skew_items, binning, 10, 80))
    for exact, interpolated, base in zip(results[None][0] + [results[None][1]], results[100][0] + [results[100][1]],
                                         tree + [skew_tree]):
        correction = exact - base
        np.testing.assert_allclose(interpolated - base, correction, atol=1e-4 * np.abs(correction).max())


def test_needs_n_s():
    """BiHalofit raises if the backend does not give n_s."""
    backend = cb.TabulatedBackend(np.logspace(-4, 1, 50), np.array([0.0, 1.0]), np.ones((2, 50)), np.array([0.0, 3e3]),
                                  np.array([2e-4, 4e-4]), np.array([1.0, 0.6]), 0.3)
    with pytest.raises(ValueError, match="n_s"):
        L, pk = np.ones(1), np.ones((1, 2))
        cb.matter.BiHalofit().correction(L, L, L, np.ones(2), pk, pk, pk, np.array([0.0, 1.0]), backend)
