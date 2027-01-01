import numpy as np
import pytest

import cosmobis as cb
from cosmobis.tracers.base import shift_stretch_nz, trapz_weights

Z = np.linspace(1e-3, 3.0, 400)


def _moments(nz):
    """Integral, mean and standard deviation of n(z) on the grid Z.

    Parameters
    ----------
    nz : array
        n(z) on Z.
    """
    w = trapz_weights(Z) * nz
    mean = np.sum(w * Z) / np.sum(w)
    return np.sum(w), mean, np.sqrt(np.sum(w * (Z - mean)**2) / np.sum(w))


def test_shift_stretch():
    """shift_stretch_nz keeps the normalisation, shifts the mean by dz and scales the width by stretch."""
    nz = np.exp(-0.5 * ((Z - 0.8) / 0.1)**2)
    n0, m0, s0 = _moments(nz)
    n1, m1, s1 = _moments(shift_stretch_nz(Z, nz, dz=0.05, stretch=1.2))
    assert n1 == pytest.approx(n0, rel=1e-6)
    assert m1 == pytest.approx(m0 + 0.05, rel=1e-6)
    assert s1 == pytest.approx(1.2 * s0, rel=1e-3)          # linear interpolation of n(z)
    np.testing.assert_array_equal(shift_stretch_nz(Z, nz, 0.05, 1.0), np.interp(Z - 0.05, Z, nz, left=0, right=0))



def test_magnification_only_is_scaled_convergence(model):
    """A tracer with zero bias and magnification only is (5 s - 2) times the convergence of its n(z).

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    """
    z = np.linspace(1e-3, 2.5, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.1)**2)
    s = 0.7
    g = cb.NumberCounts(z, nz, cb.bias.Eulerian(b1=0.0), s_mag=s, name="g")
    k = cb.Shear(z, nz, name="k")
    src = cb.Shear(z, np.exp(-0.5 * ((z - 1.2) / 0.3)**2), name="src")
    l1, l2, l3 = np.array([30, 60, 100]), np.array([40, 60, 120]), np.array([50, 60, 150])
    model = cb.Model(model.backend)
    for legs, power in (((g, g, g), 3), ((g, src, src), 1), ((src, g, g), 2)):
        ref = tuple(k if t is g else t for t in legs)
        np.testing.assert_allclose(cb.bispectrum(model, legs, l1, l2, l3),
                                   (5 * s - 2)**power * cb.bispectrum(model, ref, l1, l2, l3), rtol=1e-10)


def test_magnification_adds_linearly(model):
    """B(g, X, Y) with magnification = B(g without magnification) + (5s - 2) B(kappa, X, Y).

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    """
    z = np.linspace(1e-3, 2.5, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.1)**2)
    bias = cb.bias.Eulerian(b1=1.5, b2=0.3, bs2=-0.2)
    g0 = cb.NumberCounts(z, nz, bias, name="g")
    g = g0.replace(s_mag=np.full(len(z), 0.3))
    k = cb.Shear(z, nz, name="k")
    src = cb.Shear(z, np.exp(-0.5 * ((z - 1.2) / 0.3)**2), ia=cb.ia.TATT(A1=0.5), name="src")
    l1, l2, l3 = np.array([30, 60]), np.array([40, 60]), np.array([50, 60])
    model = cb.Model(model.backend)
    np.testing.assert_allclose(cb.bispectrum(model, (g, src, src), l1, l2, l3),
                               cb.bispectrum(model, (g0, src, src), l1, l2, l3)
                               + (5 * 0.3 - 2) * cb.bispectrum(model, (k, src, src), l1, l2, l3), rtol=1e-10)


def test_no_magnification_at_s_04(model):
    """s_mag = 0.4 gives the same bispectra as no magnification.

    Parameters
    ----------
    model : Model
        Synthetic model (fixture).
    """
    z = np.linspace(1e-3, 2.5, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.1)**2)
    g0 = cb.NumberCounts(z, nz, cb.bias.Eulerian(b1=1.5), name="g")
    model = cb.Model(model.backend)
    l = np.array([40, 80])
    np.testing.assert_allclose(cb.bispectrum(model, (g0.replace(s_mag=0.4),) * 3, l, l, l),
                               cb.bispectrum(model, (g0,) * 3, l, l, l), rtol=1e-12)


def test_ccl_magnification_matches_convergence():
    """CCL C_l of the magnification term equal (5 s - 2)^2 times those of the convergence of the same n(z)."""
    pytest.importorskip("pyccl")
    pytest.importorskip("fastpt")
    cosmo = cb.Cosmology(Omega_c=0.265, Omega_b=0.049, h=0.674, n_s=0.965, A_s=2.1e-9)
    backend = cb.CCLBackend(cosmo)
    z = np.linspace(1e-3, 2.5, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.1)**2)
    s = 0.7
    g = cb.NumberCounts(z, nz, cb.bias.Eulerian(b1=0.0), s_mag=s, name="g")
    k = cb.Shear(z, nz, name="k")
    ells = np.arange(20, 200)
    a = cb.cls.predict_ccl(backend, [g, k], ells)
    spin = ells * (ells + 1) / np.sqrt((ells + 2) * (ells + 1) * ells * (ells - 1.0))   # CCL: convergence / shear
    np.testing.assert_allclose(a("g", "g", ells), (5 * s - 2)**2 * spin**2 * a("k", "k", ells), rtol=1e-4)
    np.testing.assert_allclose(a("g", "k", ells), (5 * s - 2) * spin * a("k", "k", ells), rtol=1e-4)
