import numpy as np
import pytest

import cosmobis as cb

H = 0.6736
COSMO = cb.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.02237 / H**2, h=H, n_s=0.9649, A_s=np.exp(3.044) * 1e-10)


@pytest.fixture(scope="module")
def camb_backend():
    """CAMB backend at the test cosmology; skipped without camb."""
    pytest.importorskip("camb")
    return cb.CAMBBackend(COSMO)


def test_camb_and_ccl_backends_agree(camb_backend):
    """CCLBackend (CAMB transfer) and CAMBBackend agree on P(k), chi, H, D and Omega_m.

    Parameters
    ----------
    camb_backend : CAMBBackend
        CAMB backend at the test cosmology (fixture).
    """
    pytest.importorskip("pyccl")
    ccl_backend = cb.CCLBackend(COSMO)
    z, k = np.array([0.0, 0.5, 1.5]), np.logspace(-3, 0, 30)
    for zi in z:
        np.testing.assert_allclose(ccl_backend.pk(k, zi), camb_backend.pk(k, zi), rtol=5e-3)
    np.testing.assert_allclose(ccl_backend.chi(z[1:]), camb_backend.chi(z[1:]), rtol=1e-4)
    np.testing.assert_allclose(ccl_backend.H(z), camb_backend.H(z), rtol=1e-4)
    np.testing.assert_allclose(ccl_backend.growth(z), camb_backend.growth(z), rtol=3e-3)   # massive neutrinos: D(k)
    np.testing.assert_allclose(ccl_backend.Omega_m, camb_backend.Omega_m, rtol=1e-4)


def test_tabulated_backend(camb_backend):
    """TabulatedBackend interpolates tables of the CAMB backend.

    Parameters
    ----------
    camb_backend : CAMBBackend
        CAMB backend at the test cosmology (fixture).
    """
    k, z = np.logspace(-4, 1, 400), np.linspace(0.0, 3.0, 120)
    table = np.array([camb_backend.pk(k, zi) for zi in z])
    tab = cb.TabulatedBackend(k, z, table, camb_backend.chi(z), camb_backend.H(z), camb_backend.growth(z),
                              camb_backend.Omega_m)
    kk = np.logspace(-3, 0.5, 50)
    np.testing.assert_allclose(tab.pk(kk, 0.77), camb_backend.pk(kk, 0.77), rtol=2e-3)
    np.testing.assert_allclose(tab.chi(1.234), camb_backend.chi(1.234), rtol=1e-6)


@pytest.mark.parametrize("kind", ["ccl", "camb"])
def test_extra_camb_params(kind):
    """extra_camb_params reach CAMB: stronger AGN feedback lowers the small-scale P(k).

    Parameters
    ----------
    kind : str
        'ccl' or 'camb' backend.
    """
    pytest.importorskip("pyccl" if kind == "ccl" else "camb")
    pytest.importorskip("camb")
    Backend = cb.CCLBackend if kind == "ccl" else cb.CAMBBackend
    k = np.array([0.5, 2.0])
    p = [Backend(COSMO, halofit_version="mead2020_feedback", extra_camb_params={"HMCode_logT_AGN": t})
         .pk(k, 0.0, nonlinear=True) for t in (7.3, 8.0)]
    assert np.all(p[1] < p[0])                                     # stronger feedback, less small-scale power
