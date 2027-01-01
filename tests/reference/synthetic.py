"""Synthetic cosmology, tracers, power spectra and survey for the tests: no external code or data needed."""
import numpy as np

import cosmobis as cb

C_KM_S = 299792.458
OMEGA_M, H, N_S, SIGMA8 = 0.31, 0.674, 0.965, 0.8
SETUPS = ["shared_sample", "split_samples"]


def _trapz_cumulative(y, x):
    """Cumulative trapezoidal integral of y over x, starting at 0.

    Parameters
    ----------
    y, x : array
        Integrand and abscissae.
    """
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def _bbks(k):
    """BBKS transfer function, k in 1/Mpc.

    Parameters
    ----------
    k : array
        Wavenumbers in 1/Mpc.
    """
    q = k / (OMEGA_M * H**2)
    return np.log(1 + 2.34 * q) / (2.34 * q) * (1 + 3.89 * q + (16.1 * q)**2 + (5.46 * q)**3 + (6.71 * q)**4)**-0.25


def synthetic_backend():
    """TabulatedBackend of a flat LCDM cosmology with a BBKS linear power spectrum normalised to sigma8."""
    hubble = lambda z: 100 * H / C_KM_S * np.sqrt(OMEGA_M * (1 + z)**3 + 1 - OMEGA_M)   # H(z)/c in 1/Mpc
    z_fine = np.linspace(0.0, 4.0, 4001)
    chi_fine = _trapz_cumulative(1 / hubble(z_fine), z_fine)

    # growth D(a) proportional to H(a) int_0^a da' / (a' H(a'))^3 (exact for LCDM), normalised to D(0) = 1
    a = np.linspace(1e-4, 1.0, 20001)
    Ha = hubble(1 / a - 1)
    D_a = Ha * _trapz_cumulative(1 / (a * Ha)**3, a)
    D_a /= D_a[-1]

    k = np.logspace(-4, 1.5, 600)
    shape = k**N_S * _bbks(k)**2
    R = 8 / H
    x = k * R
    top_hat = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    sigma2 = np.trapezoid(shape * top_hat**2 * k**3 / (2 * np.pi**2), np.log(k))
    pk0 = SIGMA8**2 / sigma2 * shape

    z = np.linspace(0.0, 3.5, 351)
    D = np.interp(1 / (1 + z), a, D_a)
    pk = D[:, None]**2 * pk0[None, :]
    return cb.TabulatedBackend(k, z, pk, np.interp(z, z_fine, chi_fine), hubble(z), D, OMEGA_M, n_s=N_S)


def synthetic_tracers(setup_name):
    """Tracers G0, G1, ... (number counts) and S0, S1, ... (shear) of a setup, by label.

    Parameters
    ----------
    setup_name : str
        'shared_sample' (3 bins, lens and sources with the same n(z)) or 'split_samples' (2 + 2 bins, photo-z shifts
        and shear bias).
    """
    z = np.linspace(1e-3, 3.0, 300)
    gauss = lambda mean, width: np.exp(-0.5 * ((z - mean) / width)**2)
    ia = cb.ia.TATT(A1=0.5, A2=-0.2, Adelta=1.0, eta1=0.5, eta2=0.5)
    tracers = {}
    if setup_name == "shared_sample":
        for i, (mean, b1) in enumerate(zip((0.4, 0.7, 1.0), (1.2, 1.5, 1.8))):
            bias = cb.bias.Eulerian(b1=b1, b2=0.3 * (b1 - 1) - 0.8, bs2=-4 / 7 * (b1 - 1))
            tracers[f"G{i}"] = cb.NumberCounts(z, gauss(mean, 0.1), bias, name=f"G{i}")
            tracers[f"S{i}"] = cb.Shear(z, gauss(mean, 0.1), ia=ia, name=f"S{i}")
    else:
        for i, (mean, b1, dz) in enumerate(zip((0.3, 0.6), (1.4, 1.7), (0.01, -0.02))):
            bias = cb.bias.Eulerian(b1=b1, b2=-0.5, relations=cb.bias.coevolution)
            tracers[f"G{i}"] = cb.NumberCounts(z, gauss(mean, 0.05), bias, dz=dz, name=f"G{i}")
        for i, (mean, dz, m) in enumerate(zip((0.8, 1.2), (0.03, -0.01), (0.01, -0.02))):
            tracers[f"S{i}"] = cb.Shear(z, gauss(mean, 0.25), ia=ia, m=m, dz=dz, stretch=1.1, name=f"S{i}")
    return tracers


def synthetic_cls(backend, tracers, ells):
    """Linear Limber power spectra of all pairs of tracers (galaxies b1 delta, shear the lensing convergence).

    Parameters
    ----------
    backend : Backend
        Cosmology backend.
    tracers : dict
        {label: Tracer}.
    ells : array of int
        Consecutive multipoles.
    """
    from tests.reference.bispectrum_direct import window
    z = next(iter(tracers.values())).z
    chi, Hz = backend.chi(z), backend.H(z)
    dz = np.gradient(z)
    pk = np.array([backend.pk((ells + 0.5) / chi[i], z[i]) for i in range(len(z))])     # (Nz, Nl)
    W = {name: window(t, backend) for name, t in tracers.items()}
    names = list(tracers)
    spectra = {}
    for i, a in enumerate(names):
        for b in names[i:]:
            spectra[(a, b)] = np.sum((dz * Hz * W[a] * W[b] / chi**2)[:, None] * pk, axis=0)
    return cb.Cls(ells, spectra)


def synthetic_survey(tracers):
    """Survey with f_sky = 0.3, shot noise for the galaxies and shape noise for the shear.

    Parameters
    ----------
    tracers : dict
        {label: Tracer}.
    """
    noise = {name: cb.ShotNoise(0.5) if name[0] == "G" else cb.ShapeNoise(0.27, 3.0) for name in tracers}
    return cb.Survey(0.3, noise)
