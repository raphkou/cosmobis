import numpy as np
import pytest

import cosmobis as cb
from tests.reference.bispectrum_direct import bispectrum_direct, window


def _triplets(n=40, lmin=10, lmax=200, seed=1):
    """Random closed triangles of multipoles.

    Parameters
    ----------
    n : int
        Number of triplets.
    lmin, lmax : int
        Range of every multipole.
    seed : int
        Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    l1, l2 = rng.integers(lmin, lmax + 1, (2, 4 * n))
    l3 = rng.integers(np.maximum(np.abs(l1 - l2), lmin), np.minimum(l1 + l2, lmax) + 1)
    return l1[:n], l2[:n], l3[:n]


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


def test_windows(model, tracers):
    """Number-counts windows are the normalised n(z); shear windows match a direct lensing integral.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    for label, t in tracers.items():
        t = _plain(t)
        W = t.fields(model)[0].window
        ref = window(t, model.backend)
        if label[0] == "G":
            ref = ref / t.bias.values["b1"]
        np.testing.assert_allclose(W, ref, rtol=2e-3, atol=2e-3 * ref.max(), err_msg=label)


def test_ia_amplitudes(model, tracers):
    """TATT amplitudes follow C1 = -A1 c^eta1 C Omega_m / D, C2 = 5 A2 c^eta2 C Omega_m / D^2, C1delta = Adelta C1.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    s = next(t for label, t in tracers.items() if label[0] == "S")
    ia, backend, z = s.ia, model.backend, s.z
    C1, C2, C1delta = ia.amplitudes(z, backend)
    c = (1 + z) / (1 + ia.z_piv)
    D = backend.growth(z)
    np.testing.assert_allclose(C1, -ia.A1 * c**ia.eta1 * 0.0134 * backend.Omega_m / D, rtol=1e-12)
    np.testing.assert_allclose(C2, 5 * ia.A2 * c**ia.eta2 * 0.0134 * backend.Omega_m / D**2, rtol=1e-12)
    np.testing.assert_allclose(C1delta, ia.Adelta * C1, rtol=1e-12)


@pytest.mark.parametrize("labels", [("G0", "G0", "G0"), ("G0", "G1", "S1"), ("S0", "G1", "S1"), ("S1", "S1", "S1"),
                                    ("S0", "S1", "S1")])
def test_unbinned_against_direct(model, tracers, labels):
    """Unbinned bispectra match the tree-level formula written out directly.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    labels : tuple of 3 str
        Tracers of the legs.
    """
    t = tuple(_plain(tracers[x]) for x in labels)
    l1, l2, l3 = _triplets()
    ref = bispectrum_direct(model.backend, t, l1, l2, l3)
    np.testing.assert_allclose(cb.bispectrum(model, t, l1, l2, l3), ref, rtol=2e-3, atol=1e-4 * np.abs(ref).max())


def test_shear_bias_scales_bispectrum(model, tracers):
    """Shear bias m multiplies B by (1 + m) per shear leg.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    l1, l2, l3 = _triplets(10)
    g, s = _plain(tracers["G0"]), _plain(tracers["S1"])
    B = cb.bispectrum(model, (g, s, s), l1, l2, l3)
    np.testing.assert_allclose(cb.bispectrum(model, (g, s.replace(m=0.05), s), l1, l2, l3), 1.05 * B, rtol=1e-12)
    sm = s.replace(m=-0.1)
    np.testing.assert_allclose(cb.bispectrum(model, (g, sm, sm), l1, l2, l3), 0.81 * B, rtol=1e-12)


def test_generic_equals_separable(model, tracers):
    """The generic Limber integral equals the separable one at tree level.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    l1, l2, l3 = _triplets()
    for labels in (("G0", "G0", "G0"), ("G0", "S1", "S0"), ("S0", "S1", "S1")):
        t = tuple(tracers[x] for x in labels)
        np.testing.assert_allclose(cb.bispectrum(model, t, l1, l2, l3, method="generic"),
                                   cb.bispectrum(model, t, l1, l2, l3), rtol=1e-11)


def test_permutation_symmetry(model, tracers):
    """Permuting the tracers together with the multipoles leaves B unchanged.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    tracers : dict
        {label: Tracer} of the setup (fixture).
    """
    l1, l2, l3 = _triplets()
    a, b, c = tracers["G0"], tracers["S1"], tracers["S0"]
    np.testing.assert_allclose(cb.bispectrum(model, (a, b, c), l1, l2, l3),
                               cb.bispectrum(model, (c, a, b), l3, l1, l2), rtol=1e-12)


def test_coevolution_relation():
    """The coevolution relation sets bs2 = -4/7 (b1 - 1), also after replace."""
    bias = cb.bias.Eulerian(b1=1.7, b2=0.3, relations=cb.bias.coevolution)
    assert bias.values["bs2"] == pytest.approx(-4 / 7 * 0.7)
    assert bias.replace(b1=2.0).values["bs2"] == pytest.approx(-4 / 7)
